import triton
import triton.language as tl


@triton.jit
def cache_dot(A, B, Acc, PRECISION: tl.constexpr):
    if PRECISION == "tf32x3":
        result = tl.dot(A, B.to(tl.float32), Acc, input_precision="tf32x3")
    elif PRECISION == "bf16split":
        high = A.to(tl.bfloat16)
        residual = A - high.to(tl.float32)
        low = residual.to(tl.bfloat16)
        tail = (residual - low.to(tl.float32)).to(tl.bfloat16)
        result = tl.dot(tail, B, Acc)
        result = tl.dot(low, B, result)
        result = tl.dot(high, B, result)
    else:
        tl.static_assert(PRECISION == "fp16x3")

        high = A.to(tl.float16)
        low = (A - high.to(tl.float32)).to(tl.float16)
        result = tl.dot(high, B, Acc)
        result = tl.dot(low, B, result)
    return result
