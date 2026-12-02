import torch
import triton

from .prefill_flash_backend import require_backend
from .prefill_flash_kernels import apply_sink, gather_kv

SCALE = 0.08838834764831845


def global_attention(query, layer, new_k, new_v, base, attended, count):
    assert type(base) is int and type(count) is int
    assert base >= 0 and 0 < count <= 2048
    length = base + count
    assert length <= layer.capacity
    assert query.shape == attended.shape == (count, 4096)
    assert query.dtype == attended.dtype == torch.bfloat16
    assert query.is_contiguous() and attended.is_contiguous()
    q = query.view(1, count, 32, 128)
    k = torch.empty((1, length, 4, 128), device=query.device, dtype=torch.bfloat16)
    v = torch.empty_like(k)
    gather_kv[triton.cdiv(length * 512, 1024),](
        layer.keys,
        layer.values,
        new_k,
        new_v,
        k,
        v,
        base,
        0,
        length,
        layer.capacity,
        layer.cache.span,
        layer.cache.banked,
        False,
        layer.native.ks,
        layer.native.vs,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    result = torch.ops.aten._flash_attention_forward.default(
        q,
        k,
        v,
        None,
        None,
        count,
        length,
        0.0,
        True,
        False,
        scale=SCALE,
        window_size_left=-1,
        window_size_right=0,
    )
    raw, lse = (result[0], result[1])
    assert len(result) == 5 and result[4].numel() == 0
    assert raw.shape == q.shape and raw.dtype == torch.bfloat16 and raw.is_contiguous()
    assert lse.shape == (1, 32, count) and lse.dtype == torch.float32 and lse.is_contiguous()
    apply_sink[triton.cdiv(attended.numel(), 1024),](
        raw, lse, layer.sinks, attended, count, 1024, num_warps=4, enable_fp_fusion=False
    )


BACKEND = require_backend()
