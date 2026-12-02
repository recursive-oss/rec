import json

import torch
import triton
from safetensors import safe_open

from .kernels import project


class NVFP4Matrix:
    storage_bits = 4

    def __init__(self, packed, scales, globals_per_row):
        self.packed, self.scales, self.global_scales = (
            packed.contiguous(),
            scales.contiguous(),
            globals_per_row.contiguous(),
        )
        self.n, self.k = packed.shape[-2], packed.shape[-1] * 8
        assert self.scales.dtype == torch.float8_e4m3fn
        assert self.scales.shape == (*packed.shape[:-1], self.k // 16)
        assert self.global_scales.shape == packed.shape[:-1]

    def project(self, x, out, indices=None, per_expert=False, swiglu=False):
        selected = indices is not None
        if self.n == 150144 or self.k == 4096:
            rows, warps = 1, 1
        elif self.k == 512 and selected:
            rows, warps = 8, 1
        else:
            rows, warps = 2, 2
        return project[
            (triton.cdiv(self.n // 2 if swiglu else self.n, rows), 6 if selected else 1)
        ](
            x,
            self.packed,
            self.scales.view(torch.uint8),
            self.global_scales,
            indices,
            out,
            self.n,
            self.k,
            selected,
            per_expert,
            swiglu,
            rows,
            min(2048, triton.next_power_of_2(self.k)),
            num_warps=warps,
            enable_fp_fusion=False,
        )


class Store:
    def __init__(self, root):
        self.root = root
        self.config = json.loads((root / "config.json").read_text())
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {
            name: safe_open(root / name, framework="pt", device="cpu")
            for name in set(self.index.values())
        }

    def tensor(self, key, device="cuda"):
        if key.endswith(".gate.expert_bias"):
            assert self.config["router_expert_bias"] is False
            return torch.zeros(self.config["num_local_experts"], device=device, dtype=torch.float32)
        return self.files[self.index[key]].get_tensor(key).to(device)

    def source_matrix(self, prefix):
        w = self.tensor(prefix + ".weight", "cpu")
        assert w.dtype == torch.uint8, (prefix, w.dtype)
        s = self.tensor(prefix + ".weight_scale", "cpu")
        g = self.tensor(prefix + ".weight_scale_2", "cpu")
        assert g.numel() == 1 and s.dtype == torch.float8_e4m3fn
        return w.contiguous().view(torch.int32), s, g.float().reshape(1).expand(w.shape[0]).clone()

    def linear(self, prefixes):
        parts = [self.source_matrix(p) for p in prefixes]
        return NVFP4Matrix(*(torch.cat([p[i] for p in parts], 0).cuda() for i in range(3)))

    def experts(self, layer, projections):
        arrays = [[], [], []]
        for e in range(256):
            parts = [
                self.source_matrix(f"model.layers.{layer}.mlp.experts.{e}.{p}") for p in projections
            ]
            for i in range(3):
                arrays[i].append(torch.cat([p[i] for p in parts], 0))
        return NVFP4Matrix(*(torch.stack(a).cuda() for a in arrays))
