# Flint resident decoding on Apple M5 Ultra

[中文](M5-ULTRA.zh-CN.md)

This branch (`m5-ultra-perf`) makes rec's resident decode megakernel correct on the two-die Apple M5 Ultra, then tunes it for that chip.

- **Same output.** Every change keeps decoding bit-exact with the engine's native MLX path.
- **Ultra only.** Each change is gated on a `DeviceProfile` field that only M5 Ultra turns on, so other chips compile the same kernel source as before.

| | Commit | What it does |
| --- | --- | --- |
| 1 | `8ba61d5` | Correctness on M5 Ultra: coherent cross-die memory and MLX's Ultra attention block rule ([recursive-oss/rec#58](https://github.com/recursive-oss/rec/pull/58)) |
| 2 | `f444f1c` | QKV projection spread over all 64 threadgroups |
| 3 | `ff81a72` | int4 dot products: paired nibble masks and wide activation loads |
| 4 | `16095d7` | Attention partial: reduce-scatter score sums and a KV prefetch ring, with a build-time self-check |

## Results

Machine: Mac Studio (Mac17,15), Apple M5 Ultra, 64-core GPU, 96 GB, macOS 27.2.1, MLX 0.32.0. Weights: `RecursiveSI/flint-int4` at `3b93f90`, with manifest checksums verified.

**Served decode speed** (tok/s, median of 3, streaming `/v1/chat/completions`, temperature 0, up to 1,024 output tokens):

| Prompt | rec native path ([#55](https://github.com/recursive-oss/rec/pull/55)) | rec resident, correctness fix only (#58) | **This branch** | oMLX 0.8.4, `flint-oQ4e` |
| --- | --- | --- | --- | --- |
| ~1K | 60.1 | 257.4 | **280.8** | 139.9 |
| ~14K | 58.7 | 219.1 | **259.2** | 130.8 |
| ~44K | 39.6 | 161.4 | **202.4** | 114.9 |

- This branch decodes 1.09× / 1.18× / 1.25× faster than #58, and 2.0× / 1.98× / 1.76× faster than oMLX.
- Prefill is MLX's own code in both rec columns. On this branch it runs at 3,189 / 5,629 / 3,991 tok/s, with time to first token 0.3 / 2.5 / 11.1 s. oMLX runs at 3,852 / 3,998 / 3,247 tok/s, with 0.3 / 3.5 / 13.6 s.
- The oMLX and #55 columns were measured on 2026-11-28 with the same script. On 2026-11-30, with a video call running on the desktop, oMLX measured only 112 / 112 / 107 tok/s, while the rec numbers reproduced within 1%. The table keeps oMLX's better run.
- Every rec server here passed 11 end-to-end checks (greedy answers, determinism, tool calls, the Anthropic API, a 44K needle) and gave the same 915-token greedy reply to a fixed prompt.

**One decode step** (ms per forward pass, `m5-ultra/fwdbench.py`, three alternating runs, min–max):

| Context | #58 | + QKV over 64 groups | + int4 dot | + attention |
| --- | --- | --- | --- | --- |
| 1K | 3.93–4.05 | 3.84–3.92 | 3.65–3.75 | **3.53–3.59** |
| 14K | 4.56–4.59 | 4.48–4.55 | 4.28–4.34 | **3.85–3.96** |
| 44K | 6.27–6.38 | 6.09–6.30 | 5.98–6.05 | **4.95–5.02** |
| 65.6K | 7.54–7.57 | 7.41–7.43 | 7.17–7.34 | **5.82–5.87** |

## How the decoder works

For each token, rec runs one Metal kernel over the whole model: 49 layers, then the LM head. Servers run one kernel per packet of 8 tokens.

- **Persistent groups.** On this GPU the kernel runs 64 persistent threadgroups of 256 threads, one per GPU core. They split each phase's work between them: QKV, attention, O projection, router, experts and LM head.
- **Barriers.** Between phases the groups meet at spin barriers on device-memory counters.
- **Exchange buffers.** Groups pass intermediate results (routing scores, activations, attention partials, the new KV row) to each other through plain device buffers.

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

At 1K context one token took 3.92 ms. To see where it went, I removed one phase's compute at a time and kept all the barriers:

| Phase | ms per token |
| --- | --- |
| Expert gate/up and down (MoE) | 0.95 |
| QKV projection | 0.51 |
| Attention (1.05 at 14K) | 0.43 |
| O projection | 0.37 |
| LM head | 0.18 |
| Router | 0.06 |
| Barriers (7 per layer, ~1.9 µs each in place) | 0.64 |
| Launch, embedding, norms, the rest | ~0.5 |

What this shows:
- **Weight phases are partly latency-bound.** Inside a phase, weights stream at about 700 GB/s. The LM head reaches about 970 GB/s, but the per-layer phases are short enough that latency shows.
- **Barriers are not the problem.** A flat barrier costs about 1.2 µs. A two-level team barrier was slower (about 1.45 µs).
- **Attention grows with context.** It takes 0.43 ms at 1K and 1.05 ms at 14K, while the weight phases stay the same.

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

- **Reduce-scatter score sums.** For 8 heads it uses 9 shuffles instead of 40. On Apple GPUs `simd_sum` is an xor butterfly over masks 1–16, and the scatter keeps every addition of that butterfly, so each lane gets exactly `simd_sum` of its value. A guard kernel checks this on the GPU at build time.
- **KV prefetch ring.** The next block of keys and values loads while the current block computes: 4 tokens per block for 8 heads, otherwise 2. Positions past 65,536 stay bank-aware.

**A compiler fault, and the self-check.** Combined with the other two rewrites, several semantically equivalent variants of this partial made the Metal compiler emit a kernel that silently corrupted each thread's hidden state.
- **Evidence.**
  - In a one-layer dump, every exchanged buffer (q, k, v, partials, attention, O, MLP) matched the plain kernel bit for bit. Yet the hidden state after layer 0 was about 1e-20.
  - Under GPU shader validation, which recompiles the shader, the same build computed the right answer and reported no fault.
  - Which kernel broke (forward or a packet kernel) moved with unrelated edits.
- **What ships.** The branch keeps the one shape that is correct alone and in every combination tested. `build_decoder` also checks its own output at every startup:
  - It compares the rewritten forward kernel and the greedy, temperature-one and filtered packet kernels bit for bit against the plain kernel. The check runs on an 1,100-token state, plus the 1,024-token edge.
  - On any mismatch it falls back to the plain kernels.
  - It prints `ULTRA_ATTENTION_VERIFY` either way and costs 0.5–1 s per startup.

## Tried and dropped

| Idea | Result |
| --- | --- |
| More workers (68–128) | slower |
| Two-level team barrier | 1.45 µs vs 1.2 µs flat |
| Idle groups prefetch the next phase's weights | no gain, or 8% slower |
| Hoisting the activation preparation out of the row loops | no gain in registers; only the expert down projection gained from threadgroup staging |
| Rewriting the attention merge | about 1% at 44K; dropped to keep the kernel smaller |
| Speculative decoding (offline replay of 16 real Flint tasks) | 1.09–1.24× at best, not built |

## How correctness is checked

Every number above comes from a build that passes all of these:

- **Output fingerprint.** `fwdbench` hashes 32 greedy steps at contexts 600 and 9,000. The hashes stay `f0872296cb734218` / `61c832da13786aa8`.
- **Official validator.** `engine/tests/validate_resident.py`, unmodified, compares against the native MLX path:
  - 61 cases at contexts 34, 513 and 8,192;
  - 72 bit-exact layer traces;
  - 9 EOS and 3 cancellation stopping checks.
- **Long contexts.** The same validation at contexts 1,023, 16,384 and 33,000 (90 cases) and at 65,600 (30 cases). These cover MLX's Ultra block-rule boundaries and the second KV bank.
- **Test suites.** Engine `pytest`: 59 passed. `common` `pytest`: 11 passed.
- **Server checks.** 11 end-to-end checks against `rec-mlx serve`: greedy answers, determinism, tool calls, the Anthropic Messages API and a 44K-token needle.
- **At startup.** The attention self-check described above.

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

## Limits

- **One machine.** Everything was measured on this one machine. I have no M4 or M5 Pro/Max hardware.
  - On those chips the new `DeviceProfile` fields are off and `coherence.needed()` is false, so they compile the same source as before.
  - The one exception is the attention `parts` expression from #58. When `__ULTRA__` is 0 it reduces to the original expression.
- **Past 65,536 tokens.** The startup self-check does not cover this path, which uses the second KV bank. It is covered by the offline 65,600-token validation and a 70,000-token forward check.
