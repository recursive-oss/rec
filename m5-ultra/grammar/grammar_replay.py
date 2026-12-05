# CPU-only replay of real Flint agent turns through the Flint grammar matcher.
# Counts (a) steps whose mask differs from the previous step's and (b) steps whose
# sampled token the true mask forbids, per region, and simulates packet hit rates.
# usage: FLINT_MODEL=<flint-int4 dir> PYTHONPATH=<wt>/engine/src:<wt>/common/src python m5-ultra/grammar/grammar_replay.py <glob of pi agent events.jsonl files>
import collections
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import xgrammar as xgr

from rec_mlx.chat import load_tokenizer
from rec_mlx.grammar_builder import build_flint_glm_grammar

VOCAB = 150144
directory = Path(os.environ["FLINT_MODEL"])
tokenizer = load_tokenizer(directory)
tools = json.loads((Path(__file__).parent / "pi_tools.json").read_text())
info = xgr.TokenizerInfo.from_huggingface(
    tokenizer, vocab_size=VOCAB, stop_token_ids=[tokenizer.eos_token_id]
)
compiler = xgr.GrammarCompiler(info, cache_limit_bytes=128 * 1024**2)
ids = {m: tokenizer.convert_tokens_to_ids(m) for m in ("<think>", "</think>", "<tool_call>", "</tool_call>")}
stops = tuple(
    tokenizer.convert_tokens_to_ids(x) for x in ("<|end_of_text|>", "<|user|>", "<|observation|>")
)


def render(message, with_tools):
    think, text, calls = [], [], []
    for c in message.get("content") or []:
        if c.get("type") == "thinking":
            think.append(c.get("thinking", ""))
        elif c.get("type") == "text":
            text.append(c["text"])
        elif c.get("type") == "toolCall":
            calls.append(c)
    out = f"<think>{chr(10).join(think)}</think>" if think else ""
    out += "\n".join(text)
    if with_tools and calls:
        for call in calls:
            out += f"<tool_call>{call['name']}"
            for k, v in call["arguments"].items():
                value = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                out += f"<arg_key>{k}</arg_key><arg_value>{value}</arg_value>"
            out += "</tool_call>"
        return out, stops[2]
    return out, stops[0]


def replay(tokens, compiled):
    matcher = xgr.GrammarMatcher(compiled)
    bitmask = xgr.allocate_token_bitmask(1, VOCAB)
    view = bitmask.numpy().view(np.uint32).reshape(-1)
    masks, rejected, region, regions = [], None, "text", []
    for i, token in enumerate(tokens):
        matcher.fill_next_token_bitmask(bitmask)
        mask = view.copy()
        if token == ids["<think>"]:
            region = "think"
        elif token == ids["<tool_call>"]:
            region = "tool"
        regions.append(region)
        if token == ids["</think>"]:
            region = "text"
        if not (mask[token >> 5] >> (token & 31)) & 1:
            rejected = i
            break
        masks.append(mask)
        if not matcher.accept_token(token):
            rejected = i
            break
    return masks, regions, rejected


def simulate(masks, width=8, policy="always"):
    # Top-p design: a packet runs with its first step's mask; it is exact up to the first
    # step whose true mask differs. That step is redone on the filtered path.
    n, s = len(masks), 0
    forwards = fast_tokens = slow_tokens = misses = 0
    fast = True
    while s < n:
        if fast:
            m = 1
            while m < width and s + m < n and np.array_equal(masks[s + m], masks[s]):
                m += 1
            forwards += min(width, n - s)
            fast_tokens += m
            if s + m < n and m < width:
                misses += 1
                if policy != "always":
                    fast = False
            s += m
        else:
            end = min(n, s + width)
            forwards += end - s
            slow_tokens += end - s
            if policy == "hysteresis":
                fast = all(np.array_equal(masks[j], masks[s]) for j in range(s, end))
            else:
                fast = end == n or np.array_equal(masks[end], masks[s])
            s = end
    return dict(forwards=forwards, fast=fast_tokens, slow=slow_tokens, misses=misses, tokens=n)


pattern = sys.argv[1]
totals = {}
for label, with_tools in (("tools", True), ("no-tools", False)):
    compiled = compiler.compile_structural_tag(
        build_flint_glm_grammar(tokenizer, tools if with_tools else None)
    )
    steps = collections.Counter()
    changes = collections.Counter()
    stale_clear = collections.Counter()
    rejects = collections.Counter()
    sims = {p: collections.Counter() for p in ("always", "hysteresis", "endpoints")}
    turns = 0
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            try:
                event = json.loads(line)
            except Exception:
                continue
            if event.get("type") != "message_end" or event["message"].get("role") != "assistant":
                continue
            text, stop = render(event["message"], with_tools)
            tokens = tokenizer.encode(text, add_special_tokens=False) + [stop]
            masks, regions, rejected = replay(tokens, compiled)
            turns += 1
            if rejected is not None:
                rejects[regions[rejected]] += 1
            for i in range(len(masks)):
                steps[regions[i]] += 1
                if i and not np.array_equal(masks[i], masks[i - 1]):
                    changes[regions[i]] += 1
                start = masks[i - i % 8]
                token = tokens[i]
                if not (start[token >> 5] >> (token & 31)) & 1:
                    stale_clear[regions[i]] += 1
            for p in sims:
                sims[p].update(simulate(masks, policy=p))
    out = {
        "turns": turns,
        "steps": dict(steps),
        "mask_changes": dict(changes),
        "change_rate": {r: round(changes[r] / steps[r], 4) for r in steps},
        "outside_tool_change_rate": round(
            sum(changes[r] for r in steps if r != "tool")
            / max(1, sum(steps[r] for r in steps if r != "tool")),
            4,
        ),
        "token_forbidden_by_true_mask": dict(rejects),
        "token_forbidden_by_packet_start_mask": dict(stale_clear),
        "topp_sim": {
            p: dict(s, efficiency=round(s["tokens"] / s["forwards"], 3)) for p, s in sims.items()
        },
    }
    print("REPLAY", label, json.dumps(out), flush=True)
