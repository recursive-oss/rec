import torch
import triton
import triton.language as tl

from .kernels import decode_e2m1_pair


@triton.jit
def unpack_dense(W, S, D, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    word = tl.load(W + i // 8, i < ELEMENTS, other=0).to(tl.uint32)
    value, unused = decode_e2m1_pair(word >> 4 * (i % 8))
    scale = tl.load(S + i // 16, i < ELEMENTS, other=0)
    scale = scale.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    tl.store(D + i, value * scale, i < ELEMENTS)


def eligible(matrix, count, *, selected=False, per_expert=False, swiglu=False, order=None):
    return (
        count >= 32
        and (not selected)
        and (not per_expert)
        and (order is None)
        and (matrix.storage_bits == 4)
        and (matrix.packed.ndim == 2)
        and (
            (matrix.n, matrix.k, swiglu)
            in {
                (5120, 2048, False),
                (2048, 4096, False),
                (2048, 2048, True),
                (2048, 1024, False),
                (12288, 2048, True),
                (2048, 6144, False),
            }
        )
    )


def prepare(matrix):
    weights = getattr(matrix, "_prefill_weights", None)
    if weights is None:
        weights = torch.empty(
            (matrix.n, matrix.k), device=matrix.packed.device, dtype=torch.bfloat16
        )
        unpack_dense[triton.cdiv(matrix.n * matrix.k, 1024),](
            matrix.packed,
            matrix.scales.view(torch.uint8),
            weights,
            matrix.n * matrix.k,
            1024,
            enable_fp_fusion=False,
        )
        matrix._prefill_weights = weights
    return weights


@triton.jit
def two_sum_update(a, p, c):
    return tl.inline_asm_elementwise(
        "{\n// COMPENSATED_TWOSUM_BEGIN\n.reg .f32 two_a, two_p, two_c, two_v, two_d, two_ea, two_ep, two_err;\nmov.b32 two_a, $2;\nmov.b32 two_p, $3;\nmov.b32 two_c, $4;\nadd.rn.f32 $0, two_a, two_p;\nsub.rn.f32 two_v, $0, two_a;\nsub.rn.f32 two_d, $0, two_v;\nsub.rn.f32 two_ea, two_a, two_d;\nsub.rn.f32 two_ep, two_p, two_v;\nadd.rn.f32 two_err, two_ea, two_ep;\nadd.rn.f32 $1, two_c, two_err;\n// COMPENSATED_TWOSUM_END\n}",
        constraints="=f,=f,f,f,f",
        args=[a, p, c],
        dtype=(tl.float32, tl.float32),
        is_pure=True,
        pack=1,
    )


@triton.jit
def finish_sum(a, c):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, c],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit(do_not_specialize=["M"])
def kernel(
    X,
    W,
    G,
    Y,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    SWIGLU: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    size: tl.constexpr = N // 2 if SWIGLU else N
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    correction = tl.full((BM, BN), 0, tl.float32)
    if SWIGLU:
        up = tl.full((BM, BN), 0, tl.float32)
        up_correction = tl.full((BM, BN), 0, tl.float32)
    for block in range(tl.cdiv(K, BK)):
        ks = block * BK + inner
        x = tl.load(
            X + rows[:, None] * K + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0
        )
        w = tl.load(
            W + cols[None, :] * K + ks[:, None], (cols[None, :] < size) & (ks[:, None] < K), other=0
        )
        partial = tl.dot(x, w)
        acc, correction = two_sum_update(acc, partial, correction)
        if SWIGLU:
            wu = tl.load(
                W + (cols[None, :] + size) * K + ks[:, None],
                (cols[None, :] < size) & (ks[:, None] < K),
                other=0,
            )
            up_partial = tl.dot(x, wu)
            up, up_correction = two_sum_update(up, up_partial, up_correction)
    result = finish_sum(acc, correction)
    if SWIGLU:
        result_up = finish_sum(up, up_correction)
    result *= tl.load(G + cols, cols < size, other=0)[None, :]
    if SWIGLU:
        result_up *= tl.load(G + cols + size, cols < size, other=0)[None, :]
        result = result * tl.sigmoid(result) * result_up
    tl.store(
        Y + rows[:, None] * size + cols[None, :],
        result,
        (rows[:, None] < M) & (cols[None, :] < size),
    )


def project(matrix, x, output, count, *, swiglu=False):
    assert count > 0 and x.dtype == torch.bfloat16
    assert x.is_contiguous() and output.is_contiguous()
    assert matrix.storage_bits == 4 and matrix.packed.ndim == 2
    assert (matrix.n, matrix.k, swiglu) in {
        (5120, 2048, False),
        (2048, 4096, False),
        (2048, 2048, True),
        (2048, 1024, False),
        (12288, 2048, True),
        (2048, 6144, False),
    }
    assert x.numel() == count * matrix.k
    size = matrix.n // 2 if swiglu else matrix.n
    assert output.numel() == count * size
    extension = (matrix.n, matrix.k, swiglu) in {(12288, 2048, True), (2048, 6144, False)}
    bm, bn, bk = (64, 64, 64) if count >= 1024 and not extension else (16, 32, 64)
    assert matrix.k % (4 * bk) == 0
    return kernel[triton.cdiv(count, bm), triton.cdiv(size, bn)](
        x,
        prepare(matrix),
        matrix.global_scales,
        output,
        count,
        matrix.n,
        matrix.k,
        swiglu,
        bm,
        bn,
        bk,
        num_warps=4,
        num_stages=2,
        enable_fp_fusion=False,
    )
