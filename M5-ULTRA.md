# Flint resident decoding on Apple M5 Ultra

[中文](M5-ULTRA.zh-CN.md)

This branch (`m5-ultra-perf`) makes rec's resident decode megakernel correct on the two-die Apple M5 Ultra, then tunes decoding, prefill and serving for that chip.

- **Same output.** Every change keeps tokens, logits and KV bit-exact with the engine's existing path.
- **Ultra only.** Each change is gated on a `DeviceProfile` field that only M5 Ultra turns on, so other chips run the same code as before.

| | Commit | What it does |
| --- | --- | --- |
| 1 | `8ba61d5` | Correctness on M5 Ultra: coherent cross-die memory and MLX's Ultra attention block rule ([recursive-oss/rec#58](https://github.com/recursive-oss/rec/pull/58)) |
| 2 | `f444f1c` | QKV projection spread over all 64 threadgroups |
| 3 | `ff81a72` | int4 dot products: paired nibble masks and wide activation loads |
| 4 | `16095d7` | Attention partial: reduce-scatter score sums and a KV prefetch ring, with a startup self-check |
| 5 | `abd73b4` | Barrier skew: shorter dependent-load chains on the slowest groups' path into barriers |
| 6 | `e3ef35e` | Serving: start the next 8-token packet before streaming the current one |
| 7 | `d50c2df` | Prefill: windowed sliding attention, causal global attention, deferred KV writes, request-sized KV |
| 8 | `4cf3ee9` | Serving: greedy grammar-constrained packets run speculatively on the 8-token kernel |

## Results

Machine: Mac Studio (Mac17,15), Apple M5 Ultra, 64-core GPU, 96 GB, macOS 27.2.1, MLX 0.32.0. Weights: `RecursiveSI/flint-int4` at `3b93f90`, with manifest checksums verified.

**Served**: one session, one server at a time, streaming `/v1/chat/completions`, up to 1,024 output tokens, median of 3. The prompts are TypeScript source with a random prefix, so there are no cache hits.

| | #58 (correctness only) | This branch | oMLX 0.8.4, `flint-oQ4e` |
| --- | --- | --- | --- |
| Decode, greedy, ~1K / ~14K / ~44K (tok/s) | 262.9 / 226.1 / 165.3 | **333.1 / 293.8 / 230.3** | 144.6 / 132.2 / 118.6 |
| Decode, server default sampling (tok/s) | 246.5 / 213.1 / 158.3 | **297.4 / 266.6 / 213.5** | – |
| Time to first token (s) | 0.3 / 2.4 / 9.8 | **0.2 / 1.8 / 7.5** | 0.3 / 3.6 / 13.7 |
| Prefill (tok/s) | 3,393 / 5,810 / 4,523 | **4,569 / 7,727 / 5,852** | 3,805 / 3,864 / 3,228 |

- **Against #58,** greedy decode is 1.27× / 1.30× / 1.39× faster and default sampling 1.21× / 1.25× / 1.35×. Time to first token at ~44K drops from 9.8 s to 7.5 s.
- **Against oMLX,** greedy decode is 2.30× / 2.22× / 1.94× faster, and time to first token at ~44K is 6 s shorter.
- **Earlier reference.** rec's own native MLX path ([#55](https://github.com/recursive-oss/rec/pull/55)) decodes at 60.1 / 58.7 / 39.6 tok/s on this machine (2026-11-28, same script).
- **Default sampling** is the server's default: temperature 1.0, top_p 0.95, top_k 20, with the Flint grammar on. oMLX uses its own sampling defaults, so it has no comparable row.
- **Checks.** Every rec server here passed 11 end-to-end checks (greedy answers, determinism, tool calls, the Anthropic API, a 44K needle) and gave the same 915-token greedy reply to a fixed prompt.
- **oMLX varies with desktop load.** On the same day, with a video call open, it measured as low as 112 / 112 / 107 tok/s, while the rec numbers moved by under 1–2%.

**One decode step** (ms per forward pass, `m5-ultra/fwdbench.py`, three alternating runs, min–max). The last column was measured in a separate session against round 1 (3.48 / 3.85–3.87 / 4.87 / 5.66–5.68 ms there).

| Context | #58 | + QKV over 64 groups | + int4 dot | + attention | + barrier skew |
| --- | --- | --- | --- | --- | --- |
| 1K | 3.93–4.05 | 3.84–3.92 | 3.65–3.75 | 3.53–3.59 | **3.23–3.25** |
| 14K | 4.56–4.59 | 4.48–4.55 | 4.28–4.34 | 3.85–3.96 | **3.61–3.62** |
| 44K | 6.27–6.38 | 6.09–6.30 | 5.98–6.05 | 4.95–5.02 | **4.57–4.58** |
| 65.6K | 7.54–7.57 | 7.41–7.43 | 7.17–7.34 | 5.82–5.87 | **5.31–5.33** |

## How the decoder works

For each token, rec runs one Metal kernel over the whole model: 49 layers, then the LM head.

- **Persistent groups.** On this GPU the kernel runs 64 persistent threadgroups of 256 threads, one per GPU core. They split each phase's work between them: QKV, attention, O projection, router, experts and LM head.
- **Barriers.** Between phases the groups meet at spin barriers on device-memory counters: 7 per sparse layer.
- **Exchange buffers.** Groups pass intermediate results (routing scores, activations, attention partials, the new KV row) to each other through plain device buffers.
- **Packets.** The server decodes in packets of 8 tokens. With the default Flint grammar, a packet is 8 single-token kernels, each followed by a CPU grammar-mask step. Without a grammar, one kernel runs all 8 tokens.

## Part 1: making it correct (#58)

1. **Cross-die stale reads.** The kernels publish exchanged data with device-scope atomics and fences.
   - On one die that is enough: every group shares one cache hierarchy.
   - On the two-die Ultra, a load can still return the other die's stale line. Metal 3.2 needs `coherent(device)` on those buffers as well (MSL §4.8).
   - Before the fix, the routing test failed 518 of 518 cases. After it, the test passes 518 of 518, and 5,180 of 5,180 over 10 rounds.
   - `kernels/coherence.py` rewrites the buffer pointers at compile time, and only on Ultra.
2. **Attention block count above 8,192 tokens.** MLX's `sdpa_vector_2pass` picks a different block count on Ultra (`d`) GPUs than on other Apple GPUs, but the resident kernel copied only the non-Ultra rule.
   - The effect was a small, deterministic drift from native MLX above 8,192 tokens.
   - The kernel now follows MLX's Ultra rule.
3. **Worker count.** The Ultra profile uses 64 workers. Every count from 68 to 128 was slower.

## Part 2: where the time goes

I removed one phase's compute at a time, kept all the barriers, and timed one step.

| Phase removed | at #58, 1K | after round 1, 1K / 44K |
| --- | --- | --- |
| Expert gate/up and down (MoE) | 0.95 ms | 0.82 / 0.86 ms |
| QKV projection | 0.51 | 0.33 / 0.04 |
| Attention | 0.43 (1.05 at 14K) | 0.40 / 1.83 |
| O projection | 0.37 | 0.25 / 0.34 |
| LM head | 0.18 | 0.17 / 0.17 |
| Router | 0.06 | 0.09 / 0.13 |
| All compute (barriers kept) | – | 1.11 of 3.59 / 5.03 total |

- **Weights already stream at about 900 GB/s** on average, about 75% of nominal. The LM head and expert down projection reach 1,000–1,100 GB/s.
- **Attention at 44K is bandwidth-bound too.** Flint has 14 full-attention layers, each reading 90 MB of bf16 K/V, and they read at about 840 GB/s.
- **Barriers are the largest cost that is not bandwidth.** Removing them with compute kept saves about 1 ms at 1K. That is about 2.9 µs per barrier in place, against 1.2 µs for a barrier alone. The difference is skew: everyone waits for the slowest group.

## Part 3: the optimizations

### QKV over all 64 groups (`f444f1c`)

- **The problem.** The kernel gave each Q, K and V head to one threadgroup. On the 64-worker schedule, each kv team of 16 groups had 10 heads of 128 rows: 10 groups streamed a head each while the other 6 waited.
- **The change.** On Ultra, each team's 1,280 rows are split evenly, 80 rows per group, with the same 4-row dot products.
- **Finishing a head.** A per-head counter finds the last group to finish each head. That group normalizes the head, applies RoPE and publishes K/V. Attention still waits on a single team barrier.

### int4 dot products (`ff81a72`)

- **Why.** The int4 matvec phases are mostly memory-bound, but part of the dot-product work stays exposed. In a 49-layer microbenchmark, cold phases ran 10–35% above a loads-only floor.
- **Paired masks.** `dot16` reads its 16 packed weights with one 64-bit load. It then masks the same nibble of two weights with one 32-bit AND. Each masked half converts to the same float the scalar mask gave, so products, FMA contraction and summation order do not change.
- **Wide loads.** `load16` reads 16 activation values with two 16-byte loads instead of sixteen coherent scalar loads.
- **Test.** `tests/test_int4_dot.py` checks the rewritten functions against the originals bit for bit, over 65,536 cases.

### Attention (`16095d7`)

The attention partial was bound by instruction count and latency, not by the KV layout. The rewrite keeps each part, each part's token order and every arithmetic step:

- **Reduce-scatter score sums.** For 8 heads it uses 9 shuffles instead of 40. On Apple GPUs `simd_sum` is an xor butterfly over masks 1–16, and the scatter keeps every addition of that butterfly, so each lane gets exactly `simd_sum` of its value. A guard kernel checks this on the GPU at startup.
- **KV prefetch ring.** The next block of keys and values loads while the current block computes: 4 tokens per block for 8 heads, otherwise 2. Positions past 65,536 stay bank-aware.

### Barrier skew (`abd73b4`)

I turned on `sync_all`'s profiling hook in a diagnostic build to see who arrives last at each barrier. On Ultra one coherent device load costs about 0.25 µs, and three slow paths were loops that waited for each load before issuing the next:

- **Expert handoff.** The shared-expert team polled 16 peer flags one after another. Now each lane polls one peer, all at once.
- **Router dot product.** Its 16 loads are now issued before the dot product.
- **Attention merge.** It now runs on all 16 groups of a kv team, with four parts' loads in flight.

All sums keep their order. Per-barrier waits fell from 1.52 to 1.16 ms per token at 1K.

### A compiler fault, and the startup self-check

**The fault.** Combined with the other rewrites, several semantically equivalent variants of the attention partial made the Metal compiler emit a kernel that silently corrupted each thread's hidden state.
- In a one-layer dump, every exchanged buffer (q, k, v, partials, attention, O, MLP) matched the plain kernel bit for bit. Yet the hidden state after layer 0 was about 1e-20.
- Under GPU shader validation, which recompiles the shader, the same build computed the right answer and reported no fault.
- Which kernel broke (forward or a packet kernel) moved with unrelated edits.
- Later, a barrier variant that issued its two poll loads together was miscompiled the same way.

**The self-check.** The branch keeps shapes that are correct in every combination tested, and `build_decoder` checks itself at every startup:
- **What it compares.** The rewritten forward kernel and the greedy, temperature-one and filtered packet kernels (attention and barrier rewrites included), bit for bit against the plain kernel. The check runs on an 1,100-token state, plus the 1,024-token edge.
- **On a mismatch** it falls back to the plain kernels. That is how the barrier miscompile was caught.
- **Output and cost.** It prints `ULTRA_ATTENTION_VERIFY` either way and costs 0.5–1 s per startup.

### Packet pipelining (`e3ef35e`)

- **The gap.** The server collected a packet, streamed its 8 tokens, then built the next packet, so the GPU idled about 1.1 ms per packet (about 4%).
- **The change.** The next packet now launches as soon as the current one is collected. Two extra GPU round trips per packet are folded into the packet's own evaluation.
- **Host-side stops.** A packet launched past a stop or cancellation is never collected. It only wrote KV rows past the position, and only collection advances the position.
- **Effect.** +2.4% to +4.6% served.

### Prefill (`d50c2df`)

At ~44K, prefill time was about 40% global attention, 20% sliding attention, 30% MoE experts and the rest projections and bookkeeping. Every request also faulted in a fresh 1.8 GiB KV block.

- **Windowed sliding attention.** Sliding layers now attend each 512-query block only to its 128-aligned key window, instead of all 4,609 keys behind a mask.
- **Causal global attention.** Global layers pass `"causal"` instead of a boolean mask, so fully masked blocks are skipped.
- **Deferred KV writes.** Global-layer KV writes no longer force a sync before attention.
- **Request-sized KV blocks.** KV blocks are sized to the request, which removes the 1.8 GiB fault-in.
- **Exactness.** After a cold prefill (empty cache), logits, all 49 layers' KV, the sliding rings and the prefix checkpoints are bit-identical to stock prefill at 1K, 14K and 44K (100–102 tensors each). An 8192-token chunk changed the first greedy token and was rejected.

### Greedy grammar packets (`4cf3ee9`)

- **The cost.** The default Flint grammar puts a CPU mask step between every forward and its sample, so served requests never used the 8-token kernel. Under the server's fast CPU/GPU sync that costs about 3.5% of greedy decode and about 1% of top-p decode.
- **How often the grammar binds.** I replayed 549 real Flint agent turns (514K tokens, generated by Flint on oMLX) through the grammar:
  - outside tool calls, the mask changes on 0.12% of steps;
  - the sampled token is forbidden on 0.018% of steps, all of them tool-call keys written out of schema order.
- **The change.** Greedy and (1,1,0) requests now run the 8-token kernel with the grammar's stop tokens. The host then checks each token against the mask.
- **On a miss:**
  - **Snapshot.** Before each speculative packet, the sliding-ring rows the packet could overwrite are copied.
  - **Rollback.** Those rows are restored, the position is rewound, and decoding resumes on the per-token path.
  - **Tie guard.** A float32 guard also counts a greedy step as a miss when rounding could tie an earlier token with the maximum.
- **Top-p.** A constant-mask variant for top-p was exact but 1.5–3.8% slower served, so top-p keeps the per-token path.
- **Effect.** +2.2% to +3.0% served greedy.

## Tried and dropped

| Idea | Result |
| --- | --- |
| More workers (68–128) | slower |
| Two-level team barrier | 1.45 µs vs 1.2 µs flat |
| Idle groups prefetch the next phase's weights | no gain during QKV; about 1% during short attention |
| Hoisting the activation preparation out of the row loops | no gain in registers; only the expert down projection gained from threadgroup staging |
| Weight scale and bias stored next to each row | no gain (11.8 µs per layer either way) |
| Router over all 64 groups | under 1% |
| Issuing both barrier poll loads together | miscompiled (caught by the self-check), and not faster |
| 8192-token prefill chunks | changed the first greedy token |
| Chaining packet N+1 from N's outputs on the GPU | +0.9–1.5%; the real idle between packets is 0.35–0.40 ms |
| Constant grammar mask for top-p sampling | exact, but 1.5–3.8% slower served |
| Speculative decoding (offline replay of 16 real Flint tasks) | 1.09–1.24× at best, and it needs a multi-token kernel; not built |

## How correctness is checked

Every number above comes from a build that passes all of these:

- **Output fingerprint.** `fwdbench` hashes 32 greedy steps at contexts 600 and 9,000. The hashes stay `f0872296cb734218` / `61c832da13786aa8`.
- **Official validator.** `engine/tests/validate_resident.py`, unmodified, compares against the native MLX path:
  - 61 cases at contexts 34, 513 and 8,192;
  - 72 bit-exact layer traces;
  - 9 EOS and 3 cancellation stopping checks.
- **Long contexts.** The same validation at contexts 1,023, 16,384 and 33,000 (90 cases) and at 65,600 (30 cases). These cover MLX's Ultra block-rule boundaries and the second KV bank.
- **Prefix reuse.** `engine/tests/validate_prefix_rollback.py` passes.
- **Prefill.** Per-tensor hashes after a cold prefill match stock at 1K, 14K and 44K.
- **Serving paths, compared on and off:**
  - pipelining: 35 cases, including cancellation and prefix reuse;
  - the grammar fast path: 142 cases, including a forced miss at every packet step past position 513, cancellation and prefix reuse (`m5-ultra/grammar/grammar_ab.py`).

  In every case, tokens, logprobs, finish reasons, RNG state and KV are identical.
- **Test suites.** Engine `pytest`: 66 passed. `common` `pytest`: 11 passed.
- **Server checks.** 11 end-to-end checks against `rec-mlx serve`: greedy answers, determinism, tool calls, the Anthropic Messages API and a 44K-token needle.
- **At startup.** The self-check described above.

## Reproduce

```bash
git clone -b m5-ultra-perf https://github.com/Yutong43/rec && cd rec
python3.12 -m venv .venv && .venv/bin/pip install -e common -e engine
W=/path/to/flint-int4   # RecursiveSI/flint-int4
.venv/bin/python m5-ultra/fwdbench.py $W
.venv/bin/python engine/tests/validate_resident.py --model $W --output validate.json
.venv/bin/rec-mlx serve flint --model-dir $W --manifest $W/flint-int4.json --context-limit 65536 --port 8090
```

- On M5 Ultra the server log should print `ULTRA_ATTENTION_VERIFY {"passed": true, ...}`.
- `fwdbench` should print the two logits hashes above.
- In-process speed harnesses should set `MLX_METAL_FAST_SYNCH=1`, as `rec-mlx serve` does. Without it, grammar costs look several times larger than they are when served.

## Limits

- **One machine.** Everything was measured on this one machine. I have no M4 or M5 Pro/Max hardware.
  - On those chips the new `DeviceProfile` fields are off and `coherence.needed()` is false, so they run the same code as before.
  - The one exception is the attention `parts` expression from #58. When `__ULTRA__` is 0 it reduces to the original expression.
- **Past 65,536 tokens.** The startup self-check does not cover this path, which uses the second KV bank. It is covered by the offline 65,600-token validation and a 70,000-token forward check.
- **Benchmark prompts never hit the prefix cache.** Multi-turn agent use reuses most of each prompt, so its time to first token depends on the prefix cache, which these numbers do not measure.
  - In 549 real agent turns, each prompt was the previous prompt plus about 1,200 new tokens (median). That previous prompt is reused in full.
  - A warm prefill chunks from the end of the cached prefix, while a cold one chunks from 0. Only cold prefill was hashed against stock.
- **Agent prompts are long.** In those turns, prompts had a median of 32K tokens and a p90 of 44K, so for agent work the fair decode ratio against oMLX is the ~14K–44K one, about 1.9–2.2×, not 2.3×.
