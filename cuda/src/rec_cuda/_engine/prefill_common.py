import triton
import triton.language as tl

from . import common as k
from .prefill_dense import finish_sum, two_sum_update


@triton.jit
def embed(Embedding, Tokens, Hidden):
    batch, tile = (tl.program_id(0), tl.program_id(1))
    c = tile * 256 + tl.arange(0, 256)
    token = tl.load(Tokens + batch)
    tl.store(Hidden + batch * 2048 + c, tl.load(Embedding + token * 2048 + c))


@triton.jit
def router(X, W, Y):
    row = tl.program_id(0) * 4 + tl.arange(0, 4)
    batch = tl.program_id(1)
    c = tl.arange(0, 2048)
    x = tl.load(X + batch * 2048 + c)
    w = tl.load(W + row[:, None] * 2048 + c[None, :]).to(tl.float32)
    tl.store(Y + batch * 256 + row, tl.sum(w * x[None, :], 1))


@triton.jit
def route(Logits, Bias, Indices, Scores):
    batch = tl.program_id(0)
    k.top6_kernel(Logits + batch * 256, Bias, Indices + batch * 6, Scores + batch * 6)


@triton.jit(do_not_specialize=["COUNT"])
def router_gemm(X, W, Y, COUNT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    correction = tl.full((BM, BN), 0, tl.float32)
    for block in range(2048 // BK):
        k = block * BK + inner
        x = tl.load(X + rows[:, None] * 2048 + k[None, :], rows[:, None] < COUNT, other=0)
        weight = tl.load(W + cols[None, :] * 2048 + k[:, None]).to(tl.float32)
        partial = tl.dot(x, weight, input_precision="tf32x3")
        acc, correction = two_sum_update(acc, partial, correction)
    result = finish_sum(acc, correction)
    tl.store(Y + rows[:, None] * 256 + cols[None, :], result, rows[:, None] < COUNT)


def router_prefill(x, weight, output, count):
    if count < 32:
        return router[64, count](x, weight, output, num_warps=4, enable_fp_fusion=False)
    return router_gemm[triton.cdiv(count, 16), 8](
        x, weight, output, count, 16, 32, 32, num_warps=4, num_stages=2, enable_fp_fusion=False
    )
