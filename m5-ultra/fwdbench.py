"""Time one resident decode step and fingerprint its logits.

usage: python m5-ultra/fwdbench.py <model dir> [contexts, default 1000,14000,44000,65600]

Prints ms per forward pass (best of 3x40) at each context and a hash of 32 greedy steps' logits
at contexts 600 and 9000, which must not change between kernel variants.
"""

import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

from rec_mlx.kernels import build_decoder
from rec_mlx.quantized import QATModel

model = QATModel(Path(sys.argv[1]))
contexts = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "1000,14000,44000,65600").split(",")]
engine, resident = build_decoder(model, optimized=True)
out = {}
for context in contexts:
    session = engine.make_session(max_new_tokens=200)
    session.prefill(list(range(1000, 1000 + context)))
    for _ in range(8):
        engine.forward(session._state, 7, 49)
    runs = []
    for _ in range(3):
        started = time.perf_counter()
        for _ in range(40):
            engine.forward(session._state, 7, 49)
        runs.append((time.perf_counter() - started) / 40 * 1e3)
    out[f"ms@{context}"] = round(min(runs), 4)
    del session
for context in (600, 9000):
    session = engine.make_session(max_new_tokens=64)
    session.prefill(list(range(2000, 2000 + context)))
    token, digest = 7, hashlib.sha256()
    for _ in range(32):
        logits, _trace = engine.forward(session._state, token, 49)
        digest.update(bytes(memoryview(mx.array(logits).astype(mx.float32))))
        token = int(mx.argmax(logits).item())
    out[f"logits_sha@{context}"] = digest.hexdigest()[:16]
print(json.dumps(out), flush=True)
