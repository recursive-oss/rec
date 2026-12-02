import torch
import triton
import triton.language as tl


@triton.jit
def router_gemv(X, W, Y, ROWS: tl.constexpr):
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 2048)
    x = tl.load(X + c).to(tl.float32)
    w = tl.load(W + r[:, None] * 2048 + c[None, :]).to(tl.float32)
    tl.store(Y + r, tl.sum(w * x[None, :], 1))


@triton.jit
def top6_kernel(Logits, Bias, Indices, Scores):
    r = tl.arange(0, 256)
    p = tl.sigmoid(tl.load(Logits + r))
    adjusted = p + tl.load(Bias + r).to(tl.float32)
    slots = tl.arange(0, 8)
    selected = tl.full((8,), 0, tl.float32)
    for i in range(6):
        maximum = tl.max(adjusted, 0)

        chosen = tl.max(tl.where(adjusted == maximum, r, -1), 0)
        probability = tl.sum(tl.where(r == chosen, p, 0), 0)
        tl.store(Indices + i, chosen)
        selected = tl.where(slots == i, probability, selected)
        adjusted = tl.where(r == chosen, -float("inf"), adjusted)
    selected /= tl.sum(selected, 0)
    tl.store(Scores + slots, selected, slots < 6)


@triton.jit
def ordered_add(x, y):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[x, y],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def combine_norm_kernel(
    Routed, Scores, Shared, Residual, Output, Norm, Normalized, MOE: tl.constexpr
):
    c = tl.arange(0, 2048)
    shared = tl.load(Shared + c).to(tl.float32)
    if MOE:
        total = tl.full((2048,), 0, tl.float32)
        for i in range(6):
            total = ordered_add(
                total, tl.load(Routed + i * 2048 + c).to(tl.float32) * tl.load(Scores + i)
            )
        mlp = (
            ordered_add(total.to(Output.dtype.element_ty).to(tl.float32), shared)
            .to(Output.dtype.element_ty)
            .to(tl.float32)
        )
    else:
        mlp = shared
    hidden = (
        ordered_add(mlp, tl.load(Residual + c).to(tl.float32))
        .to(Output.dtype.element_ty)
        .to(tl.float32)
    )
    tl.store(Output + c, hidden)
    inv = tl.rsqrt(tl.sum(hidden * hidden, 0) / 2048 + 1e-6)
    tl.store(Normalized + c, hidden * inv * tl.load(Norm + c).to(tl.float32))


@triton.jit
def attention_reduce(Partial, Maxima, Sums, Sinks, Output, PARTS: tl.constexpr, PAD: tl.constexpr):
    h = tl.program_id(0)
    p = tl.arange(0, PAD)
    d = tl.arange(0, 128)
    maxima = tl.load(Maxima + h * PARTS + p, p < PARTS, other=-1e30)
    sink = tl.load(Sinks + h).to(tl.float32)
    maximum = tl.maximum(tl.max(maxima, 0), sink)
    factors = tl.exp(maxima - maximum)
    sums = tl.load(Sums + h * PARTS + p, p < PARTS, other=0)
    denominator = tl.sum(factors * sums, 0) + tl.exp(sink - maximum)
    values = tl.load(
        Partial + (h * PARTS + p[:, None]) * 128 + d[None, :], p[:, None] < PARTS, other=0
    )
    tl.store(Output + h * 128 + d, tl.sum(values * factors[:, None], 0) / denominator)


@triton.jit
def embed_kernel(Embedding, Token, Hidden):
    d = tl.program_id(0) * 256 + tl.arange(0, 256)
    token = tl.load(Token)
    tl.store(Hidden + d, tl.load(Embedding + token * 2048 + d))


def attention_scratch(capacity, block=64):
    parts = triton.cdiv(capacity, block)
    scratch = (
        torch.empty((32, parts, 128), device="cuda", dtype=torch.float32),
        torch.empty((32, parts), device="cuda", dtype=torch.float32),
        torch.empty((32, parts), device="cuda", dtype=torch.float32),
    )

    if parts > 128:
        groups = triton.cdiv(parts, 128)
        scratch += (
            torch.empty((32, groups, 128), device="cuda", dtype=torch.float32),
            torch.empty((32, groups), device="cuda", dtype=torch.float32),
            torch.empty((32, groups), device="cuda", dtype=torch.float32),
        )
    return scratch
