# In-process decode speed: Flint grammar with the fast path off and on, and no grammar, alternating.
# usage: FLINT_MODEL=<flint-int4 dir> PYTHONPATH=<wt>/engine/src:<wt>/common/src python m5-ultra/grammar/grammar_speed.py
# Add MLX_METAL_FAST_SYNCH=1 to match `rec-mlx serve` (--fast-sync is its default); without it the
# per-token grammar path pays ~11% more for CPU/GPU handoffs than it does when served.
import dataclasses
import json
import os
import statistics
import threading
from pathlib import Path

import mlx.core as mx

from rec_mlx.chat import load_tokenizer
from rec_mlx.engine import Engine, Sampling
from rec_mlx.kernels import build_decoder
from rec_mlx.quantized import QATModel

directory = Path(os.environ["FLINT_MODEL"])
model = QATModel(directory)
runtime, resident = build_decoder(model, optimized=True)
mx.eval(runtime.model.native.parameters())
api = Engine.__new__(Engine)
api.mx, api.runtime, api.resident_sampler = mx, runtime, resident
api.tokenizer = load_tokenizer(directory)
api.context_limit, api.eos = model.context_limit, set(model.eos_tokens)
api._prompt_cache = api._prefix_preparation = api._constraints = None
api.enforce_tool_schemas = False
api._constraints_lock = threading.Lock()
on = runtime.device_profile
off = dataclasses.replace(on, grammar_fast_path=False)
tools = json.loads((Path(__file__).parent / "pi_tools.json").read_text())
corpus = "".join(p.read_text() for p in sorted(Path.home().glob("pugport-public/src/server/*.ts")))
repeats = int(os.environ.get("REPEATS", "3"))
cases = []
for chars in (3700, 52000):
    prompt = api.prompt([{"role": "user", "content": corpus[:chars] + "\n\nQuestion: Explain in detail what this code does."}])
    cases.append((prompt, None))
cases.append(
    (
        api.prompt(
            [
                {"role": "system", "content": "You are a coding agent. Use the tools to act; do not ask questions."},
                {"role": "user", "content": corpus[:3700] + "\n\nWrite this code to /tmp/copy.ts with the write tool, adding a header comment."},
            ],
            tools=tools,
        ),
        tools,
    )
)
counts = {}
if os.environ.get("DIAG"):
    from rec_mlx.kernels.grammar_fast import GrammarPackets

    speculative, exact, replay = (
        GrammarPackets._collect_speculative,
        GrammarPackets._collect_exact,
        GrammarPackets._replay,
    )

    def count_speculative(self, packet, token, start):
        counts["speculative"] = counts.get("speculative", 0) + 1
        return speculative(self, packet, token, start)

    def count_exact(self, packet, start):
        counts["exact"] = counts.get("exact", 0) + 1
        return exact(self, packet, start)

    def count_replay(self, tokens, guard):
        valid, mask = replay(self, tokens, guard)
        if valid < len(tokens):
            counts.setdefault("misses", []).append((valid, api.tokenizer.decode(tokens[max(0, valid - 3) : valid + 1])))
        return valid, mask

    GrammarPackets._collect_speculative = count_speculative
    GrammarPackets._collect_exact = count_exact
    GrammarPackets._replay = count_replay
samplings = {
    "greedy": Sampling(max_tokens=400, seed=7, temperature=0),
    "default": Sampling(max_tokens=400, seed=7),
    "t0.6": Sampling(max_tokens=400, seed=7, temperature=0.6, top_p=0.95, top_k=20),
}
for prompt, tool_list in cases:
    for name, sampling in samplings.items():
        speeds, tokens = {"none": [], "off": [], "on": []}, {}
        for _ in range(repeats):
            for label in ("none", "off", "on"):
                runtime.device_profile = on if label == "on" else off
                api._prompt_cache = None
                grammar = None if label == "none" else api.constraints.tools(tool_list)
                counts.clear()
                events = list(api.generate_tokens(prompt, sampling, grammar=grammar))
                if counts and label == "on" and _ == 0:
                    print("DIAG", len(prompt), name, json.dumps(counts, ensure_ascii=False), flush=True)
                speeds[label].append(events[-1]["metrics"]["decode_tokens_per_second"])
                tokens[label] = [e["token"] for e in events if "token" in e]
        median = {k: round(statistics.median(v), 1) for k, v in speeds.items()}
        print(
            "SPEED",
            json.dumps(
                {
                    "prompt": len(prompt),
                    "tools": tool_list is not None,
                    "sampling": name,
                    "median": median,
                    "gain": round(median["on"] / median["off"] - 1, 4),
                    "runs": {k: [round(x, 1) for x in v] for k, v in speeds.items()},
                    "same_on_off": tokens["on"] == tokens["off"],
                    "same_as_none": tokens["off"] == tokens["none"],
                    "lengths": {k: len(v) for k, v in tokens.items()},
                }
            ),
            flush=True,
        )
