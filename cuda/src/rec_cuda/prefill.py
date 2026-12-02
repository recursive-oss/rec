import math
import struct

import torch
import triton

from ._engine import prefill_common as common
from ._engine import prefill_kernels as kernels
from ._engine.prefill_flash import global_attention
from ._engine.prefill_project import Batch
from ._engine.prefill_sliding import sliding_attention_stream
from .prefix import PREFILL_CHUNK_SIZE


def reciprocal_fp32(scale):
    assert math.isfinite(scale) and scale > 0
    assert struct.unpack("<f", struct.pack("<f", scale))[0] == scale
    result = struct.unpack("<f", struct.pack("<f", 1.0 / scale))[0]
    assert math.isfinite(result) and result > 0
    return result


def run(engine, tokens, start, *, should_stop, chunk_size=PREFILL_CHUNK_SIZE, on_commit=None):
    device = engine.hidden.device

    def empty(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device=device, dtype=dtype)

    for offset in range(0, len(tokens), chunk_size):
        if on_commit is None:
            torch.cuda.synchronize()
        if should_stop():
            return start + offset
        chunk = tokens[offset : offset + chunk_size]
        count, base = (len(chunk), start + offset)
        for layer in engine.layers:
            if not layer.rotary:
                layer.cache.grow(base + count)
        position = torch.tensor(base, device=device, dtype=torch.int32)
        ids = torch.tensor(chunk, device=device, dtype=torch.int32)
        hidden, normalized = (empty(count, 2048, dtype=torch.float32), empty(count, 2048))
        router = empty(count, 2048, dtype=torch.float32)
        common.embed[count, 8](engine.embedding, ids, hidden)
        kernels.norm[count,](
            hidden, engine.layers[0].norm, normalized, hidden, router, False, enable_fp_fusion=True
        )
        for index, layer in enumerate(engine.layers):
            if should_stop():
                torch.cuda.synchronize()
                return base
            work = Batch(count, empty(count, 6, dtype=torch.int32))
            qkv, query = (empty(count, 5120), empty(count, 4096))
            keys, values = (
                empty(count, 4, 128, dtype=engine.kv_dtype),
                empty(count, 4, 128, dtype=engine.kv_dtype),
            )
            work.project(layer.qkv, normalized, qkv)
            ks, vs = (layer.native.ks, layer.native.vs)
            kernels.stage_qk[36, count](
                qkv,
                layer.qn,
                layer.kn,
                query,
                keys,
                values,
                position,
                layer.rotary,
                reciprocal_fp32(ks),
                reciprocal_fp32(vs),
                True,
                num_warps=4,
                enable_fp_fusion=False,
            )
            attended = empty(count, 4096)
            if layer.rotary:
                if should_stop():
                    torch.cuda.synchronize()
                    return base
                sliding_attention_stream[4, triton.cdiv(count, 8)](
                    query,
                    layer.keys,
                    layer.values,
                    keys,
                    values,
                    position,
                    layer.sinks,
                    attended,
                    layer.capacity,
                    ks,
                    vs,
                    count,
                    8,
                    count,
                    RowStart=0,
                    num_warps=8,
                    num_stages=1,
                    enable_fp_fusion=False,
                )
                if should_stop():
                    torch.cuda.synchronize()
                    return base
            else:
                if should_stop():
                    torch.cuda.synchronize()
                    return base
                global_attention(query, layer, keys, values, base, attended, count)
                if should_stop():
                    torch.cuda.synchronize()
                    return base
            projected = empty(count, 2048, dtype=torch.float32)
            work.project(layer.out, attended, projected)
            kernels.norm[count,](
                projected, layer.post_norm, normalized, hidden, router, True, enable_fp_fusion=True
            )
            activation, shared = (
                empty(count, layer.width),
                empty(count, 2048, dtype=torch.float32),
            )
            work.project(layer.shared_gu, normalized, activation, swiglu=True)
            work.project(layer.shared_down, activation, shared)
            routed, scores = (
                empty(count, 6, 2048, dtype=torch.float32),
                empty(count, 6, dtype=torch.float32),
            )
            if layer.moe:
                logits = empty(count, 256, dtype=torch.float32)
                common.router_prefill(router, layer.router, logits, count)
                common.route[count,](logits, layer.bias, work.ids, scores)
                order = torch.argsort(work.ids.flatten(), stable=True)
                expert_activation = empty(count, 6, 512)
                work.project(
                    layer.expert_gu,
                    normalized,
                    expert_activation,
                    selected=True,
                    swiglu=True,
                    order=order,
                )
                work.project(
                    layer.expert_down,
                    expert_activation,
                    routed,
                    selected=True,
                    per_expert=True,
                    order=order,
                )
            next_norm = engine.layers[index + 1].norm if index < 48 else engine.final_norm
            kernels.combine[count,](
                routed,
                scores,
                shared,
                hidden,
                next_norm,
                normalized,
                router,
                layer.moe,
                num_warps=8,
                enable_fp_fusion=False,
            )
            layer.cache.write(base, keys, values)
        engine.hidden.copy_(hidden[-1])
        engine.normalized.copy_(normalized[-1])
        engine.head.project(engine.normalized, engine.logits)
        engine.position.fill_(base + count)
        if on_commit is not None:
            on_commit(base + count)
    return start + len(tokens)
