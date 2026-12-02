import torch
import triton
import triton.language as tl

from . import common
from .common import ordered_add


@triton.jit
def rms_kernel(X, W, Y, R, ADD: tl.constexpr, N: tl.constexpr, RouterNorm):
    c = tl.arange(0, N)
    x = tl.load(X + c).to(tl.float32)
    if ADD:
        x = (x + tl.load(R + c).to(tl.float32)).to(R.dtype.element_ty).to(tl.float32)
        tl.store(R + c, x)
    inv = tl.rsqrt(tl.sum(x * x, 0) / N + 1e-6)
    result = x * inv * tl.load(W + c).to(tl.float32)
    tl.store(Y + c, result)
    tl.store(RouterNorm + c, result)


@triton.jit
def combine_norm_kernel(
    Routed, Scores, Shared, Residual, Output, Norm, Normalized, MOE: tl.constexpr, RouterNorm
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
    result = hidden * inv * tl.load(Norm + c).to(tl.float32)
    tl.store(Normalized + c, result)
    tl.store(RouterNorm + c, result)


class WithRouterCopy:
    def __init__(self, kernel, shadow):
        self.kernel, self.shadow = kernel, shadow

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            return self.kernel[grid](*args, self.shadow, **kwargs)

        return launch


class Router:
    def __init__(self, kernel, shadow):
        self.kernel, self.shadow = kernel, shadow

    def __getitem__(self, grid):
        def launch(x, *args, **kwargs):
            return self.kernel[grid](self.shadow, *args, **kwargs)

        return launch


def enable(engine):
    engine.router_normalized = torch.empty(2048, device="cuda", dtype=torch.float32)
    engine.ops.rms_kernel = WithRouterCopy(rms_kernel, engine.router_normalized)
    engine.ops.combine_norm_kernel = WithRouterCopy(combine_norm_kernel, engine.router_normalized)
    engine.ops.router_gemv = Router(common.router_gemv, engine.router_normalized)
    for name in (
        "normalized",
        "qkv",
        "attended",
        "activation",
        "expert_activation",
    ):
        setattr(engine, name, getattr(engine, name).to(torch.bfloat16))
