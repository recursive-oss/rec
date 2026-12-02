import argparse
import json
import math
import threading
import urllib.request
from pathlib import Path

from rec_cuda.engine import Engine, Sampling
from rec_cuda.prefix import PREFILL_CHUNK_SIZE
from rec_cuda.server import make_server


def check_tokens(report, output, name, actual, expected):
    if actual["tokens"] != expected["tokens"]:
        report.setdefault("failures", []).append(
            {"check": name, "actual": actual, "expected": expected}
        )
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")


def consume(engine, ids, sampling, *, packet=8, cancel_after=None, **options):
    tokens, logprobs = [], []
    events = engine.generate_tokens(
        ids,
        sampling,
        packet_size=packet,
        should_stop=lambda: cancel_after is not None and len(tokens) >= cancel_after,
        **options,
    )
    try:
        for event in events:
            if "metrics" in event:
                return {"tokens": tokens, "logprobs": logprobs, **event["metrics"]}
            tokens.append(event["token"])
            if "logprob" in event:
                logprobs.append(event["logprob"])
    finally:
        events.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=8192)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    engine = Engine(args.model, args.manifest, context_limit=args.context, chat_template="flint")
    prompt = [{"role": "user", "content": "What is 17 times 23? Answer briefly."}]
    ids = engine.prompt(prompt)
    report = {"startup": engine.startup, "decode": [], "complete": False}
    for length in (len(ids), 520):
        prefix = (ids * (length // len(ids) + 1))[:length]
        for temperature, penalty in ((0, 0), (1, 0), (0.6, 1)):
            settings = Sampling(
                temperature=temperature,
                top_p=0.95,
                top_k=20,
                presence_penalty=penalty,
                seed=2**40 + 42,
                max_tokens=64,
            )
            engine.reset()
            cold = consume(engine, prefix, settings, packet=1)
            warm = consume(engine, prefix, settings)
            check_tokens(report, args.output, "warm replay", warm, cold)
            assert warm["cached_prompt_tokens"] == length

            eos, engine.eos = engine.eos, set()
            try:
                cancelled = consume(engine, prefix, settings, cancel_after=2)
            finally:
                engine.eos = eos
            assert cancelled["generated_tokens"] == 2
            assert cancelled["finish_reason"] == "cancelled"
            check_tokens(
                report,
                args.output,
                "replay after cancellation",
                consume(engine, prefix, settings),
                cold,
            )
            report["decode"].append(
                {"length": length, "temperature": temperature, "presence_penalty": penalty}
            )

    settings = Sampling(temperature=0, max_tokens=64)
    report["extended_prefixes"] = []
    for length in (520, 2568):
        prefix = (ids * (length // len(ids) + 1))[:length]
        extended = prefix + ids
        engine.reset()
        consume(engine, prefix, settings)
        cached = consume(engine, extended, settings)
        assert cached["cached_prompt_tokens"] == length // PREFILL_CHUNK_SIZE * PREFILL_CHUNK_SIZE
        engine.reset()
        check_tokens(
            report,
            args.output,
            "extended prefix replay",
            cached,
            consume(engine, extended, settings),
        )
        report["extended_prefixes"].append(
            {"length": length, "cached_prompt_tokens": cached["cached_prompt_tokens"]}
        )

    constraint = engine.constraints.ebnf('root ::= "391"')
    constrained = consume(engine, ids, settings, grammar=constraint, return_logprobs=True)
    assert (
        engine.tokenizer.decode([t for t in constrained["tokens"] if t not in constraint.stops])
        == "391"
    )
    assert len(constrained["logprobs"]) == constrained["generated_tokens"]
    assert all(math.isfinite(p) and p <= 0 for p in constrained["logprobs"])

    server = make_server(
        engine, ("127.0.0.1", 0), args.output / "metrics.jsonl", api_key="validation-key"
    )
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    body = {"model": "flint", "messages": prompt, "temperature": 0, "max_tokens": 256}

    def post(body):
        return urllib.request.urlopen(
            urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                json.dumps(body).encode(),
                {"Content-Type": "application/json", "Authorization": "Bearer validation-key"},
            ),
            timeout=180,
        )

    try:
        with post(body) as response:
            result = json.load(response)
        assert "391" in result["choices"][0]["message"]["content"]
        with post({**body, "stream": True, "stream_options": {"include_usage": True}}) as response:
            chunks = [json.loads(line[6:]) for line in response if line.startswith(b"data: {")]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        assert text == result["choices"][0]["message"]["content"]
        assert chunks[-1]["usage"]["completion_tokens"] == result["usage"]["completion_tokens"]
    finally:
        server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join()
    report.update(
        complete=True,
        passed=not report.get("failures"),
        cache_replay=not report.get("failures"),
        constrained_logprobs=True,
        http_streaming=True,
    )
    (args.output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    assert report["passed"], f"GPU validation failed; see {args.output / 'validation.json'}"


if __name__ == "__main__":
    main()
