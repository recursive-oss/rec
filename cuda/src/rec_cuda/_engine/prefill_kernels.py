import triton
import triton.language as tl
from triton.language.extra import libdevice

from .buffers import combine_norm_kernel, rms_kernel
from .cache_dot import cache_dot
from .kv import addresses


@triton.jit
def norm(X, W, Y, Residual, Router, ADD: tl.constexpr):
    row = tl.program_id(0) * 2048
    rms_kernel(X + row, W, Y + row, Residual + row, ADD, 2048, Router + row)


@triton.jit
def combine(Routed, Scores, Shared, Hidden, W, Normalized, Router, MOE: tl.constexpr):
    row = tl.program_id(0)
    combine_norm_kernel(
        Routed + row * 6 * 2048,
        Scores + row * 6,
        Shared + row * 2048,
        Hidden + row * 2048,
        Hidden + row * 2048,
        W,
        Normalized + row * 2048,
        MOE,
        Router + row * 2048,
    )


@triton.jit
def stage_qk(
    QKV,
    QN,
    KN,
    Q,
    K,
    V,
    Position,
    ROTARY: tl.constexpr,
    KS_INV,
    VS_INV,
    FP8: tl.constexpr,
):
    h, row = (tl.program_id(0), tl.program_id(1))
    c = tl.arange(0, 128)
    x = tl.load(QKV + row * 5120 + h * 128 + c).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(QN + c) if h < 32 else tl.load(KN + c)
    x = (
        (x * tl.rsqrt(tl.sum(x * x, 0) / 128 + 1e-06) * weight.to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    if ROTARY:
        paired = tl.gather(x, (c + 64) % 128, axis=0)

        angle = (tl.load(Position) + row).to(tl.float32) * libdevice.exp(
            (c % 64).to(tl.float32) * (-18.420680743952367 / 128)
        )
        x = x * tl.cos(angle) + tl.where(c < 64, -paired, paired) * tl.sin(angle)
    if h < 32:
        tl.store(Q + (row * 32 + h) * 128 + c, x.to(tl.bfloat16))
    else:
        destination = (row * 4 + h - 32) * 128 + c
        x = x.to(tl.bfloat16).to(tl.float32)
        v = tl.load(QKV + row * 5120 + 4608 + (h - 32) * 128 + c).to(tl.bfloat16).to(tl.float32)
        if FP8:
            x = tl.clamp(x * KS_INV, -448.0, 448.0)
            v = tl.clamp(v * VS_INV, -448.0, 448.0)
        tl.store(K + destination, x)
        tl.store(V + destination, v)


@triton.jit(do_not_specialize=["RowStart", "BATCH", "CHUNK"])
def global_parts(
    Q,
    K,
    V,
    NewK,
    NewV,
    Position,
    Partial,
    Maxima,
    Sums,
    LENGTH: tl.constexpr,
    PARTS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    BANKED: tl.constexpr,
    SPAN: tl.constexpr,
    BATCH,
    GROUP: tl.constexpr,
    CHUNK,
    RowStart=0,
):
    kv, part, group = (tl.program_id(0), tl.program_id(1), tl.program_id(2))
    row = tl.arange(0, GROUP * 8)
    query_index = group * GROUP + row // 8
    heads = kv * 8 + row % 8
    channel = tl.arange(0, 128)
    slots = part * 128 + tl.arange(0, 128)
    origin = tl.load(Position)
    base = origin + RowStart
    if part * 128 <= base + tl.minimum(group * GROUP + GROUP - 1, BATCH - 1):
        if BANKED:
            key_address = addresses(K, kv, slots, channel, SPAN, LENGTH)
            value_address = addresses(V, kv, slots, channel, SPAN, LENGTH)
        else:
            offset = (kv * LENGTH + slots[:, None]) * 128 + channel[None, :]
            key_address, value_address = K + offset, V + offset
        new_address = ((slots[:, None] - origin) * 4 + kv) * 128 + channel[None, :]
        keys = tl.load(key_address, (slots[:, None] < origin), other=0.0).to(tl.float32)
        keys += tl.load(
            NewK + new_address,
            (slots[:, None] >= origin) & (slots[:, None] < origin + CHUNK),
            other=0.0,
        ).to(tl.float32)
        keys = (keys * KS).to(tl.bfloat16)
        query = tl.load(
            Q + (query_index[:, None] * 32 + heads[:, None]) * 128 + channel[None, :],
            query_index[:, None] < BATCH,
            other=0,
        )
        logits = tl.dot(query, tl.trans(keys)) * 0.08838834764831845
        valid = (slots[None, :] < LENGTH) & (slots[None, :] <= base + query_index[:, None])
        logits = tl.where(valid, logits, -float("inf"))
        maximum = tl.where(part * 128 <= base + query_index, tl.max(logits, 1), -1e30)
        probs = tl.exp(logits - maximum[:, None])
        values = tl.load(value_address, (slots[:, None] < origin), other=0.0).to(tl.float32)
        values += tl.load(
            NewV + new_address,
            (slots[:, None] >= origin) & (slots[:, None] < origin + CHUNK),
            other=0.0,
        ).to(tl.float32)
        values = (values * VS).to(tl.bfloat16)
        result = cache_dot(probs, values, tl.zeros((GROUP * 8, 128), tl.float32), "bf16split")
        total = tl.sum(probs, 1)
    else:
        result = tl.zeros((GROUP * 8, 128), tl.float32)
        maximum = tl.full((GROUP * 8,), -1e30, tl.float32)
        total = tl.zeros((GROUP * 8,), tl.float32)
    output_heads = query_index * 32 + heads
    tl.store(
        Partial + (output_heads[:, None] * PARTS + part) * 128 + channel[None, :],
        result,
        query_index[:, None] < BATCH,
    )
    tl.store(Maxima + output_heads * PARTS + part, maximum, query_index < BATCH)
    tl.store(Sums + output_heads * PARTS + part, total, query_index < BATCH)
