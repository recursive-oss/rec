import weakref

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from . import common
from .cache_dot import cache_dot
from .kv import addresses
from .reduction import reduction_factors, reduction_values


@triton.jit
def qk_cache_kernel(
    QKV,
    QN,
    KN,
    Q,
    KC,
    VC,
    Position,
    CAPACITY: tl.constexpr,
    ROTARY: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    SPAN: tl.constexpr,
    BANKED: tl.constexpr,
):
    h = tl.program_id(0)
    c = tl.arange(0, 128)
    pos = tl.load(Position)
    x = tl.load(QKV + h * 128 + c).to(tl.bfloat16).to(tl.float32)
    norm = tl.load(QN + c) if h < 32 else tl.load(KN + c)
    x = (
        (x * tl.rsqrt(tl.sum(x * x, 0) / 128 + 1e-6) * norm.to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    if ROTARY:
        paired = tl.gather(x, (c + 64) % 128, axis=0)

        angle = pos.to(tl.float32) * libdevice.exp(
            (c % 64).to(tl.float32) * (-18.420680743952367 / 128)
        )
        x = x * tl.cos(angle) + tl.where(c < 64, -paired, paired) * tl.sin(angle)
    if h < 32:
        tl.store(Q + h * 128 + c, x.to(tl.bfloat16))
    else:
        if not BANKED:
            key_address = KC + ((h - 32) * CAPACITY + pos % CAPACITY) * 128 + c
            value_address = VC + ((h - 32) * CAPACITY + pos % CAPACITY) * 128 + c
        else:
            key_base = tl.load(KC + pos // SPAN).to(tl.pointer_type(tl.float8e4nv))
            value_base = tl.load(VC + pos // SPAN).to(tl.pointer_type(tl.float8e4nv))
            key_address = key_base + ((h - 32) * SPAN + pos % SPAN) * 128 + c
            value_address = value_base + ((h - 32) * SPAN + pos % SPAN) * 128 + c
        x = x.to(tl.bfloat16).to(tl.float32)
        tl.store(key_address, tl.clamp(x / KS, -448.0, 448.0))
        v = tl.load(QKV + 4608 + (h - 32) * 128 + c)
        v = v.to(tl.bfloat16).to(tl.float32)
        tl.store(value_address, tl.clamp(v / VS, -448.0, 448.0))


@triton.jit
def tensor_parts_kernel(
    Q,
    K,
    V,
    Position,
    Partial,
    Maxima,
    Sums,
    CAPACITY: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
    PRECISION: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BANKED: tl.constexpr,
    SPAN: tl.constexpr,
    PERSISTENT: tl.constexpr = False,
):
    kv_head, begin = tl.program_id(0), tl.program_id(1)
    end = tl.minimum(PARTS, tl.cdiv(tl.load(Position) + 1, BLOCK)) if PERSISTENT else begin + 1
    stride = 512 if PERSISTENT else 1
    for part in range(begin, end, stride):
        row = tl.arange(0, 16)
        channel = tl.arange(0, 128)
        tokens = part * BLOCK + tl.arange(0, BLOCK)
        position = tl.load(Position)
        heads = kv_head * 8 + row
        if part * BLOCK <= position:
            valid = (tokens < CAPACITY) & (tokens <= position)
            query = tl.load(
                Q + heads[:, None] * 128 + channel[None, :], row[:, None] < 8, other=0.0
            )
            if not BANKED:
                offset = (kv_head * CAPACITY + tokens[:, None]) * 128 + channel[None, :]
                key_address, value_address = K + offset, V + offset
            else:
                key_address = addresses(K, kv_head, tokens, channel, SPAN, CAPACITY)
                value_address = addresses(V, kv_head, tokens, channel, SPAN, CAPACITY)
            keys = (tl.load(key_address, valid[:, None], other=0.0).to(tl.float32) * KS).to(
                tl.bfloat16
            )
            logits = tl.dot(query.to(tl.bfloat16), tl.trans(keys))
            logits = tl.where(valid[None, :], logits * 0.08838834764831845, -float("inf"))
            maximum = tl.max(logits, 1)
            probabilities = tl.exp(logits - maximum[:, None])
            values = (tl.load(value_address, valid[:, None], other=0.0).to(tl.float32) * VS).to(
                tl.bfloat16
            )
            result = cache_dot(probabilities, values, tl.zeros((16, 128), tl.float32), PRECISION)
            total = tl.sum(probabilities, 1)
        else:
            result = tl.zeros((16, 128), tl.float32)
            maximum = tl.full((16,), -1e30, tl.float32)
            total = tl.zeros((16,), tl.float32)
        destination = (heads[:, None] * PARTS + part) * 128 + channel[None, :]
        tl.store(Partial + destination, result, row[:, None] < 8)
        tl.store(Maxima + heads * PARTS + part, maximum, row < 8)
        tl.store(Sums + heads * PARTS + part, total, row < 8)


class Attention:
    def __init__(self, layer, scales, block):
        self.layer = weakref.proxy(layer)
        self.ks, self.vs = scales
        self.block = block
        self.parts = triton.cdiv(layer.capacity, self.block)
        self.scratch = common.attention_scratch(layer.capacity, self.block)
        self.split_reduction = not layer.rotary and self.parts > 256
        if self.split_reduction:
            self.factors = torch.empty((32, self.parts), device="cuda", dtype=torch.float32)
            self.denominator = torch.empty(32, device="cuda", dtype=torch.float32)

    def write(self, engine, layer):
        qk_cache_kernel[(36,)](
            engine.qkv,
            layer.qn,
            layer.kn,
            engine.query,
            layer.keys,
            layer.values,
            engine.position,
            layer.capacity,
            layer.rotary,
            self.ks,
            self.vs,
            layer.cache.span,
            layer.cache.banked,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def attend(self, engine):
        layer = self.layer
        partial, maxima, sums = self.scratch[:3]
        args = (
            engine.query,
            layer.keys,
            layer.values,
            engine.position,
            partial,
            maxima,
            sums,
            layer.capacity,
            self.parts,
            self.block,
        )
        tensor_parts_kernel[(4, min(self.parts, 512) if self.split_reduction else self.parts)](
            *args,
            "bf16split",
            self.ks,
            self.vs,
            layer.cache.banked,
            layer.cache.span,
            PERSISTENT=self.split_reduction,
            num_warps=8,
            num_stages=1,
            enable_fp_fusion=False,
        )
        if self.split_reduction:
            reduction_factors[(32, 1)](
                maxima,
                sums,
                layer.sinks,
                self.factors,
                self.denominator,
                self.parts,
                triton.next_power_of_2(self.parts),
                Position=engine.position,
                num_warps=4,
                enable_fp_fusion=True,
            )
            reduction_values[(32, 1, 2)](
                partial,
                self.factors,
                self.denominator,
                engine.attended,
                self.parts,
                triton.next_power_of_2(self.parts),
                64,
                Position=engine.position,
                ACTIVE_ONLY=True,
                num_warps=4,
                enable_fp_fusion=True,
            )
        else:
            common.attention_reduce[(32,)](
                partial,
                maxima,
                sums,
                layer.sinks,
                engine.attended,
                self.parts,
                triton.next_power_of_2(self.parts),
                num_warps=4,
            )
