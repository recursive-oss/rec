import triton
import triton.language as tl


@triton.jit(do_not_specialize=["ORIGIN", "BEGIN", "LENGTH"])
def gather_kv(
    K,
    V,
    NewK,
    NewV,
    OutK,
    OutV,
    ORIGIN,
    BEGIN,
    LENGTH,
    CAPACITY: tl.constexpr,
    SPAN: tl.constexpr,
    BANKED: tl.constexpr,
    LOCAL: tl.constexpr,
    KS,
    VS,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = x < LENGTH * 4 * 128
    token = BEGIN + x // 512
    head = x // 128 % 4
    channel = x % 128
    old = valid & (token < ORIGIN)
    new = valid & (token >= ORIGIN)
    if BANKED:
        kp = tl.load(K + token // SPAN, old, other=0).to(tl.pointer_type(tl.float8e4nv))
        vp = tl.load(V + token // SPAN, old, other=0).to(tl.pointer_type(tl.float8e4nv))
        offset = (head * SPAN + token % SPAN) * 128 + channel
        ka = kp + offset
        va = vp + offset
    else:
        slot = token % CAPACITY if LOCAL else token
        offset = (head * CAPACITY + slot) * 128 + channel
        ka = K + offset
        va = V + offset
    new_offset = ((token - ORIGIN) * 4 + head) * 128 + channel
    k = tl.load(ka, old, other=0.0).to(tl.float32) + tl.load(NewK + new_offset, new, other=0.0).to(
        tl.float32
    )
    v = tl.load(va, old, other=0.0).to(tl.float32) + tl.load(NewV + new_offset, new, other=0.0).to(
        tl.float32
    )
    tl.store(OutK + x, (k * KS).to(tl.bfloat16), valid)
    tl.store(OutV + x, (v * VS).to(tl.bfloat16), valid)


@triton.jit(do_not_specialize=["Q"])
def apply_sink(Input, LSE, Sinks, Output, Q, BLOCK: tl.constexpr):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = x < Q * 32 * 128
    q = x // 4096
    h = x // 128 % 32
    lse = tl.load(LSE + h * Q + q, valid, other=0)
    sink = tl.load(Sinks + h, valid, other=0)
    d = lse - sink
    e = tl.exp(-tl.abs(d))
    factor = tl.where(d >= 0, 1 / (1 + e), e / (1 + e))
    value = tl.load(Input + x, valid, other=0).to(tl.float32)
    tl.store(Output + x, (value * factor).to(tl.bfloat16), valid)
