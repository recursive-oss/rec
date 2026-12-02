import argparse
import json
import signal
import threading
from dataclasses import asdict
from pathlib import Path

from rec.common.serving import ENFORCE_TOOL_SCHEMAS, GRAMMAR, Sampling

from .engine import ContextLimitError, Engine
from .metrics import record

DEFAULTS = Sampling()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("chat", "serve", "warmup"))
    parser.add_argument("model", choices=("flint",))
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--context-limit", type=int, default=8192)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--chat-template", help="Template file or flint for the bundled chat template"
    )
    parser.add_argument("--grammar", choices=("none", "flint"), default=GRAMMAR)
    parser.add_argument("--enforce-tool-schemas", action="store_true", default=ENFORCE_TOOL_SCHEMAS)
    parser.add_argument("--api-key-file", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--temperature", type=float, default=DEFAULTS.temperature)
    parser.add_argument("--top-p", type=float, default=DEFAULTS.top_p)
    parser.add_argument("--top-k", type=int, default=DEFAULTS.top_k)
    parser.add_argument("--presence-penalty", type=float, default=DEFAULTS.presence_penalty)
    parser.add_argument("--max-tokens", type=int, default=DEFAULTS.max_tokens)
    parser.add_argument(
        "--warmup-tokens",
        type=int,
        default=1024,
        help="Prepare a short request before readiness; 0 disables preparation",
    )
    args = parser.parse_args()
    if args.warmup_tokens < 0:
        parser.error("--warmup-tokens must be nonnegative")
    if args.warmup_tokens and args.context_limit < 2:
        parser.error("Warmup requires --context-limit >= 2")
    if args.grammar == "flint" and args.chat_template is None:
        args.chat_template = "flint"
    try:
        settings = Sampling(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            max_tokens=args.max_tokens,
        )
    except ValueError as error:
        parser.error(str(error))
    key = None
    if args.api_key_file is not None:
        key = args.api_key_file.read_text().strip()
        if not key or any(c.isspace() for c in key):
            parser.error("API-key file must contain one nonempty token")
    engine = Engine(
        args.model_dir,
        args.manifest,
        context_limit=args.context_limit,
        chat_template=args.chat_template,
        enforce_tool_schemas=args.enforce_tool_schemas,
    )
    preparation = None
    if args.warmup_tokens:
        from .startup import warmup

        preparation = warmup(
            engine, settings, prompt_tokens=args.warmup_tokens, grammar_mode=args.grammar
        )
    print(
        json.dumps(
            {
                "event": "ready",
                "grammar": args.grammar,
                "enforce_tool_schemas": args.enforce_tool_schemas,
                "checkpoint": engine.identity["model_id"],
                "sampling": asdict(settings),
                **engine.startup,
                "warmup": preparation,
            }
        ),
        flush=True,
    )
    if args.command == "warmup":
        return
    if args.command == "serve":
        from .server import make_server

        server = make_server(
            engine,
            ("127.0.0.1", args.port),
            args.metrics,
            defaults=settings,
            api_key=key,
            grammar_mode=args.grammar,
        )

        def stop(signum, frame):
            server.stopping.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        print(f"Listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        finally:
            server.stopping.set()
            server.admission.wait()
            server.server_close()
        return
    chat(engine, settings, args.metrics, grammar_mode=args.grammar)


def chat(engine, settings, metrics_path, *, grammar_mode=GRAMMAR):
    constraint = engine.constraints.tools() if grammar_mode == "flint" else None
    messages = []
    while True:
        try:
            text = input("\nYou: ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text == "/quit":
            return
        if text == "/reset":
            messages.clear()
            engine.reset()
            continue
        messages.append({"role": "user", "content": text})
        emitted = ""
        turn_settings = settings
        events = engine.generate(
            messages, turn_settings, **({} if constraint is None else {"grammar": constraint})
        )
        try:
            for event in events:
                if "metrics" in event:
                    record(
                        metrics_path, engine.identity["model_id"], turn_settings, event["metrics"]
                    )
                else:
                    print(event["text"], end="", flush=True)
                    emitted += event["text"]
        except ContextLimitError as error:
            messages.pop()
            print(str(error))
            continue
        except KeyboardInterrupt:
            print("\nGeneration interrupted.")
            if emitted:
                messages.append({"role": "assistant", "content": emitted})
            else:
                messages.pop()
            continue
        finally:
            events.close()
        messages.append({"role": "assistant", "content": emitted})
        print()


if __name__ == "__main__":
    main()
