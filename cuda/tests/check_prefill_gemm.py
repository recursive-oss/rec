import argparse
import json
from pathlib import Path

import torch
from rec_cuda._engine import prefill_dense
from rec_cuda._engine.prefill_project import Batch
from rec_cuda._engine.weights import NVFP4Matrix


def guarded_output(shape, dtype):
    count = 1
    for size in shape:
        count *= size
    storage = torch.full((count + 128,), 23, device="cuda", dtype=dtype)
    output = storage[64:-64].view(shape)
    output.fill_(float("nan"))
    return storage, output


def assess(storage, output, reference):
    actual, truth = output.double(), reference.double()
    difference = actual - truth
    finite = bool(torch.isfinite(actual).all())
    guards = bool((storage[:64] == 23).all() & (storage[-64:] == 23).all())
    relative = float(difference.norm() / truth.norm().clamp_min(1e-30))
    limit = 3e-4 if output.dtype == torch.bfloat16 else 1e-5
    return {
        "finite": finite,
        "guard_regions_unchanged": guards,
        "relative_l2": relative,
        "relative_l2_limit": limit,
        "max_absolute": float(difference.abs().max()),
        "reference_rms": float(truth.square().mean().sqrt()),
        "passed": finite and guards and relative <= limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    report = {"complete": False, "rows": [], "scope": "GPU component regression only"}
    torch.manual_seed(53463)
    try:
        report["device"] = torch.cuda.get_device_name()
        report["torch"] = torch.__version__

        scale_bits = torch.arange(256, device="cuda", dtype=torch.int32)
        scale_bits = scale_bits[(scale_bits != 127) & (scale_bits != 255)].to(torch.uint8)
        scales = scale_bits.repeat_interleave(16).reshape(-1, 1).view(torch.float8_e4m3fn)
        nibble = torch.arange(16, device="cuda", dtype=torch.int32).repeat(254)
        packed = torch.zeros((4064, 2), device="cuda", dtype=torch.int32)
        for shift in range(8):
            packed |= nibble[:, None] << (shift * 4)
        weight = NVFP4Matrix(packed, scales, torch.ones(4064, device="cuda"))
        lookup = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
        )
        expected = lookup[nibble.long(), None] * scales.float()
        expanded = prefill_dense.prepare(weight)
        report["finite_decode_pairs"] = 4064
        report["finite_decode_exact"] = bool(torch.equal(expanded.float(), expected.expand(-1, 16)))
        assert report["finite_decode_exact"]

        for n, k, swiglu in [
            (5120, 2048, False),
            (2048, 4096, False),
            (2048, 2048, True),
            (2048, 1024, False),
        ]:
            packed = torch.randint(-(2**31), 2**31, (n, k // 8), device="cuda", dtype=torch.int32)
            scales = (torch.rand(n, k // 16, device="cuda") * 0.25).to(torch.float8_e4m3fn)
            weight = NVFP4Matrix(packed, scales, torch.rand(n, device="cuda") * 0.1)

            x = torch.randn(33, k, device="cuda", dtype=torch.bfloat16) * 0.1
            dtype = torch.bfloat16 if swiglu or n == 5120 else torch.float32
            storage, output = guarded_output((33, n // 2 if swiglu else n), dtype)
            compiled = Batch(33).project(weight, x, output, swiglu=swiglu)
            first_cache = prefill_dense.prepare(weight)
            assert first_cache is prefill_dense.prepare(weight)

            ks = torch.arange(k, device="cuda")
            codes = (packed.to(torch.int64)[:, ks // 8] >> (4 * (ks % 8))) & 15
            decoded = lookup[codes].double() * scales.double().repeat_interleave(16, dim=1)
            assert torch.equal(first_cache.double(), decoded)
            truth = (x.double() @ decoded.T) * weight.global_scales.double()
            if swiglu:
                gate, up = truth.chunk(2, dim=1)
                truth = gate * torch.sigmoid(gate) * up
            row = {
                "kind": "dense",
                "n": n,
                "k": k,
                "count": 33,
                "swiglu": swiglu,
                **assess(storage, output, truth.to(dtype)),
            }
            report["rows"].append(row)
            assert row["passed"], row

            tail_storage, tail_output = guarded_output((32, output.shape[1]), dtype)
            tail_compiled = Batch(32).project(weight, x[:32], tail_output, swiglu=swiglu)
            row = {
                "kind": "dense_tail_reuse",
                "n": n,
                "k": k,
                "count": 32,
                "swiglu": swiglu,
                "compiled_hash": compiled.hash,
                "tail_compiled_hash": tail_compiled.hash,
                "same_compiled_specialization": compiled.hash == tail_compiled.hash,
                **assess(tail_storage, tail_output, truth[:32].to(dtype)),
            }
            report["rows"].append(row)
            assert row["passed"] and row["same_compiled_specialization"], row

        torch.cuda.synchronize()
        report["complete"] = True
    finally:
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
