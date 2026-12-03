import time
from dataclasses import replace


def warmup(engine, sampling, *, prompt_tokens=1024, grammar_mode="none"):
    if prompt_tokens < 1 or engine.context_limit < 2:
        raise ValueError("Warmup requires a positive prompt length and context limit >= 2")
    started = time.perf_counter()
    count = min(prompt_tokens, engine.context_limit - 1)
    constraint = engine.constraints.tools() if grammar_mode == "flint" else None
    options = {} if constraint is None else {"grammar": constraint}
    ids = engine.prompt(
        [{"role": "user", "content": "Hello " * count}],
        **options,
    )[-count:]
    settings = replace(
        sampling, max_tokens=min(9, sampling.max_tokens, engine.context_limit - len(ids))
    )
    engine.reset()
    events = engine.generate_tokens(ids, settings, **options)
    try:
        metrics = next(event["metrics"] for event in events if "metrics" in event)
    finally:
        try:
            events.close()
        finally:
            engine.reset()
    return {
        "seconds": time.perf_counter() - started,
        "prompt_tokens": metrics["prompt_tokens"],
        "generated_tokens": metrics["generated_tokens"],
    }
