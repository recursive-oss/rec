# In-process exactness A/B of the grammar fast path: identical events, logprobs, finish reasons,
# RNG state and KV storage with the fast path on and off, plus forced misses, cancellation and
# prefix reuse.
# usage: FLINT_MODEL=<flint-int4 dir> PYTHONPATH=<wt>/engine/src:<wt>/common/src python m5-ultra/grammar/grammar_ab.py
# Add MLX_METAL_FAST_SYNCH=1 to match `rec-mlx serve` (--fast-sync is its default); without it the
# per-token grammar path pays ~11% more for CPU/GPU handoffs than it does when served.
import dataclasses
import hashlib
import json
import os
import sys
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np

from rec_mlx.chat import load_tokenizer
from rec_mlx.engine import Engine, Sampling
from rec_mlx.kernels import build_decoder
from rec_mlx.kernels.grammar_fast import GrammarPackets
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
assert on.grammar_fast_path and on.pipeline_packets
profiles = {
    "off": dataclasses.replace(on, grammar_fast_path=False),
    "on": on,
    "off-nopipe": dataclasses.replace(on, grammar_fast_path=False, pipeline_packets=False),
    "on-nopipe": dataclasses.replace(on, pipeline_packets=False),
}
tools = json.loads((Path(__file__).parent / "pi_tools.json").read_text())
corpus = "".join(p.read_text() for p in sorted(Path.home().glob("pugport-public/src/server/*.ts"))[:40])
prompts = {
    "code": (
        api.prompt([{"role": "user", "content": corpus[:3700] + "\n\nQuestion: Explain in detail what this code does."}]),
        None,
    ),
    "tools": (
        api.prompt(
            [
                {"role": "system", "content": "You are a coding agent. Use the tools to act; do not ask questions."},
                {"role": "user", "content": "Find which TypeScript files under src/server mention 'lock', then read the first one and fix any typo you see."},
            ],
            tools=tools,
        ),
        tools,
    ),
    "short": (api.prompt([{"role": "user", "content": "Think step by step, then write a short story about a pug who learns to code."}]), None),
}
samplings = {
    "greedy": dict(temperature=0),
    "t1": dict(temperature=1.0, top_p=1.0, top_k=0),
    "default": dict(),
    "t0.6": dict(temperature=0.6, top_p=0.95, top_k=20),
}
stats = {"misses": 0, "speculative": 0}
force = {"packet": None, "step": None}
collect, step_ok = GrammarPackets._collect_speculative, GrammarPackets._step_ok
current = {}


def counting_collect(self, packet, token, start):
    stats["speculative"] += 1
    current["force"] = force["step"] if stats["speculative"] == force["packet"] else None
    return collect(self, packet, token, start)


def forcing_step_ok(self, step, token, mask, guard):
    if current.get("force") == step:
        return False
    ok = step_ok(self, step, token, mask, guard)
    stats["misses"] += not ok
    if not ok and os.environ.get("AB_DEBUG"):
        bit = bool((mask[token >> 5] >> (token & 31)) & 1)
        print("MISS", step, token, repr(api.tokenizer.decode([token])), "guard", None if guard is None else guard[step], "bit", bit, flush=True)
    return ok


GrammarPackets._collect_speculative = counting_collect
GrammarPackets._step_ok = forcing_step_ok


def kv_digest(final):
    storage = api._prompt_cache.storage
    local = storage.global_elements
    digest = hashlib.sha256()
    sliding = storage.banks[0].reshape(-1)[local : local + storage.local_elements]
    digest.update(np.array(sliding.view(mx.uint16)).tobytes())
    for index, row in enumerate(storage.rows[:49]):
        if row[1]:
            digest.update(np.array(storage.layer(index, final).view(mx.uint16)).tobytes())
    return digest.hexdigest()[:16]


def run(profile, prompt, tool_list, sampling, *, stop_after=None, logprobs=False, reuse=False):
    runtime.device_profile = profiles[profile]
    if not reuse:
        api._prompt_cache = None
    emitted = []
    stats["misses"] = stats["speculative"] = 0
    events = api.generate_tokens(
        prompt,
        sampling,
        should_stop=lambda: stop_after is not None and len(emitted) >= stop_after,
        grammar=api.constraints.tools(tool_list),
        return_logprobs=logprobs,
    )
    metrics = None
    for event in events:
        if "metrics" in event:
            metrics = dict(event["metrics"], finish_reason=event["finish_reason"])
        else:
            emitted.append(event)
    random = np.array(mx.random.state[0]).tolist()
    digest = kv_digest(len(prompt) + len(metrics["token_ids"]) - 1) if stop_after is None else None
    record = dict(
        events=emitted,
        tokens=metrics["token_ids"],
        finish=metrics["finish_reason"],
        logprobs=metrics.get("token_logprobs"),
        accepted=metrics.get("grammar_accepted_tokens"),
        random=random,
        kv=digest,
        misses=stats["misses"],
        speculative=stats["speculative"],
    )
    return record


def compare(a, b):
    keys = ["events", "tokens", "finish", "logprobs", "accepted", "random", "kv"]
    return [k for k in keys if a[k] != b[k]]


failures = 0


def check(label, a, b, extra=""):
    global failures
    diff = compare(a, b)
    failures += bool(diff)
    text = api.tokenizer.decode(b["tokens"][:60]).replace("\n", "\\n")
    print(
        f"{'OK ' if not diff else 'BAD'} {label} tokens={len(b['tokens'])} finish={b['finish']} "
        f"spec={b['speculative']} misses={b['misses']} tool_call={150010 in b['tokens']} "
        f"think_end={150007 in b['tokens']} {extra}{' diff=' + ','.join(diff) if diff else ''} "
        f"text={text[:90]!r}",
        flush=True,
    )


only = os.environ.get("AB_ONLY")
if only == "smoke":
    for prompt_name in ("code", "tools"):
        prompt, tool_list = prompts[prompt_name]
        for sampling_name in ("greedy", "default"):
            sampling = Sampling(max_tokens=80, seed=7, **samplings[sampling_name])
            a = run("off", prompt, tool_list, sampling)
            b = run("on", prompt, tool_list, sampling)
            check(f"smoke {prompt_name} {sampling_name}", a, b)
if not only or only == "main":
    for prompt_name, (prompt, tool_list) in prompts.items():
        for sampling_name, settings in samplings.items():
            for logprobs in (False, True):
                maximum = 600 if prompt_name == "short" else 300
                sampling = Sampling(max_tokens=maximum, seed=7, **settings)
                for pipe in ("", "-nopipe"):
                    if pipe and (logprobs or sampling_name in ("t1", "t0.6")):
                        continue
                    a = run("off" + pipe, prompt, tool_list, sampling, logprobs=logprobs)
                    b = run("on" + pipe, prompt, tool_list, sampling, logprobs=logprobs)
                    check(f"{prompt_name} {sampling_name}{' logprobs' if logprobs else ''}{pipe} prompt={len(prompt)}", a, b)

if not only or only == "forced":
    prompt, tool_list = prompts["code"]
    for sampling_name, settings, logprobs in (
        ("greedy", dict(temperature=0), False),
        ("t1", dict(temperature=1.0, top_p=1.0, top_k=0), False),
    ):
        sampling = Sampling(max_tokens=120, seed=11, **settings)
        reference = run("off", prompt, tool_list, sampling, logprobs=logprobs)
        for pipe in ("", "-nopipe"):
            for packet in (3, 6):
                for step in range(8):
                    force.update(packet=packet, step=step)
                    b = run("on" + pipe, prompt, tool_list, sampling, logprobs=logprobs)
                    force.update(packet=None, step=None)
                    check(f"forced {sampling_name}{pipe} packet={packet} step={step} prompt={len(prompt)}", reference, b)

if not only or only == "cancel":
    prompt, tool_list = prompts["code"]
    for sampling_name, settings in (("greedy", dict(temperature=0)), ("t1", dict(temperature=1.0, top_p=1.0, top_k=0))):
        for maximum, stop_after in ((70, 5), (70, 13), (70, 21), (17, 2)):
            sampling = Sampling(max_tokens=maximum, seed=7, **settings)
            for pipe in ("", "-nopipe"):
                a = run("off" + pipe, prompt, tool_list, sampling, stop_after=stop_after)
                again_a = run("off" + pipe, prompt, tool_list, sampling, reuse=True)
                b = run("on" + pipe, prompt, tool_list, sampling, stop_after=stop_after)
                again_b = run("on" + pipe, prompt, tool_list, sampling, reuse=True)
                same = a["events"] == b["events"] and a["tokens"] == b["tokens"] and a["finish"] == b["finish"]
                reuse = not compare(again_a, again_b)
                failures += not (same and reuse)
                print(
                    f"{'OK ' if same and reuse else 'BAD'} cancel {sampling_name}{pipe} max={maximum} "
                    f"stop_after={stop_after} tokens={len(b['events'])} reuse={reuse}",
                    flush=True,
                )

print("AB_FAILURES", failures, flush=True)
sys.exit(1 if failures else 0)
