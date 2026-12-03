import argparse
import json
import time
from pathlib import Path

import torch
from rec_cuda.engine import Engine
from rec_cuda.prefill import run
from rec_cuda.sampling import Sampler


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    e = Engine(a.model, a.manifest, context_limit=a.context)
    t = e.runtime
    for layer in t.layers:
        layer.native.split_reduction = False
    t.sample = Sampler(t)
    legacy = t.capture()
    for layer in t.layers:
        layer.native.split_reduction = not layer.rotary and layer.native.parts > 256

    def clear():
        t.position.zero_()
        for layer in t.layers:
            layer.cache.zero_()

    pattern = e.tokenizer.encode(
        "Explain how binary search works and why its running time is logarithmic. "
    )
    rows = []
    for count in (13, 127, 520, 2048, 2108):
        ids = (pattern * (count // len(pattern) + 1))[:count]
        clear()
        started = time.perf_counter()
        for token in ids:
            t.token.fill_(token)
            legacy.replay()
        torch.cuda.synchronize()
        serial_seconds = time.perf_counter() - started
        logits, hidden = t.logits.clone(), t.hidden.clone()
        kv = [layer.cache.snapshot() for layer in t.layers]
        clear()
        run(t, ids, 0, should_stop=lambda: False)
        torch.cuda.synchronize()
        exact_logits = torch.equal(logits, t.logits)
        exact_hidden = torch.equal(hidden, t.hidden)
        exact_kv = all(
            torch.equal(k, actual_k) and torch.equal(v, actual_v)
            for saved, layer in zip(kv, t.layers, strict=True)
            for (k, v), (actual_k, actual_v) in zip(saved, layer.cache.blocks, strict=True)
        )
        assert exact_logits and exact_hidden and exact_kv, count
        row = {
            "tokens": count,
            "context_limit": a.context,
            "physical_capacity": t.capacity,
            "legacy_serial_seconds": serial_seconds,
            "exact_logits": exact_logits,
            "exact_hidden": exact_hidden,
            "exact_kv": exact_kv,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    a.output.write_text(json.dumps({"complete": True, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
