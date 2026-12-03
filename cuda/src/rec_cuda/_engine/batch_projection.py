import triton
import triton.language as tl

from .kernels import decode_e2m1_pair, load_inputs


@triton.jit(do_not_specialize=["BATCH"])
def project_batch(
    X,
    W,
    S,
    G,
    Ids,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    SELECT: tl.constexpr,
    PER_EXPERT: tl.constexpr,
    SWIGLU: tl.constexpr,
    ROWS: tl.constexpr,
    BK: tl.constexpr,
    BATCH=1,
    Order=None,
    SORTED: tl.constexpr = False,
):
    if SORTED:
        flat = tl.load(Order + tl.program_id(0) % (BATCH * 6))
        token, slot = (flat // 6, flat % 6)
        tile = tl.program_id(0) // (BATCH * 6)
    else:
        slot = tl.program_id(1)
        token = tl.program_id(0) % BATCH
        tile = tl.program_id(0) // BATCH
    expert = tl.load(Ids + token * 6 + slot) if SELECT else 0
    size: tl.constexpr = N // 2 if SWIGLU else N
    r = tile * ROWS + tl.arange(0, ROWS)
    acc = tl.full((ROWS,), 0, tl.float32)
    up = tl.full((ROWS,), 0, tl.float32)
    for b in range(tl.cdiv(K, BK)):
        words = b * (BK // 8) + tl.arange(0, BK // 8)
        mask = (r[:, None] < size) & (words[None, :] < K // 8)
        address = (expert * N + r[:, None]) * (K // 8) + words[None, :]
        w = tl.load(W + address, mask, other=0).to(tl.uint32)
        if SWIGLU:
            wu = tl.load(W + address + size * (K // 8), mask, other=0).to(tl.uint32)
        x = load_inputs(X + (token * 6 + slot if PER_EXPERT else token) * K + words * 8)
        partial = tl.full((ROWS, BK // 8), 0, tl.float32)
        partial_up = tl.full((ROWS, BK // 8), 0, tl.float32)
        for pair in tl.static_range(4):
            lo, hi = decode_e2m1_pair(w >> 8 * pair)
            partial += lo * x[2 * pair][None, :]
            partial += hi * x[2 * pair + 1][None, :]
            if SWIGLU:
                lo, hi = decode_e2m1_pair(wu >> 8 * pair)
                partial_up += lo * x[2 * pair][None, :]
                partial_up += hi * x[2 * pair + 1][None, :]
        groups = b * (BK // 16) + tl.arange(0, BK // 16)
        address_s = (expert * N + r[:, None]) * (K // 16) + groups[None, :]
        mask_s = (r[:, None] < size) & (groups[None, :] < K // 16)
        scale = (
            tl.load(S + address_s, mask_s, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        )
        dot = tl.sum(tl.reshape(partial, (ROWS, BK // 16, 2)), 2)
        acc += tl.sum(dot * scale, 1)
        if SWIGLU:
            scale_up = (
                tl.load(S + address_s + size * (K // 16), mask_s, other=0)
                .to(tl.float8e4nv, bitcast=True)
                .to(tl.float32)
            )
            dot_up = tl.sum(tl.reshape(partial_up, (ROWS, BK // 16, 2)), 2)
            up += tl.sum(dot_up * scale_up, 1)
    acc *= tl.load(G + expert * N + r, r < size, other=0.0)
    if SWIGLU:
        up *= tl.load(G + expert * N + r + size, r < size, other=0.0)
        acc = acc * tl.sigmoid(acc) * up
    destination = token * 6 + slot if SELECT else token
    tl.store(Y + destination * size + r, acc, r < size)
