import hashlib
import json
import threading
import time
from importlib.resources import files
from pathlib import Path

from rec.common.serving import ENFORCE_TOOL_SCHEMAS
from rec.common.serving import Sampling as Sampling

from .checkpoint import validate
from .prefix import PrefixCache


class ContextLimitError(ValueError):
    pass


class Engine:
    def __init__(
        self,
        directory,
        manifest_path,
        *,
        context_limit=8192,
        chat_template=None,
        enforce_tool_schemas=ENFORCE_TOOL_SCHEMAS,
    ):
        import torch
        from transformers import PreTrainedTokenizerFast

        from ._engine import buffers
        from ._engine.attention import Attention
        from ._engine.core import Engine as Target
        from ._engine.weights import Store

        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
            raise RuntimeError("This build requires an NVIDIA Blackwell SM12x GPU")
        self.identity = validate(directory, manifest_path)
        if not 1 <= context_limit <= self.identity["max_context"]:
            raise ValueError("Context limit exceeds the selected checkpoint profile")
        self.context_limit = context_limit
        self._prefix = PrefixCache()
        self._constraints = None
        self.enforce_tool_schemas = enforce_tool_schemas
        self._constraints_lock = threading.Lock()
        self._grammar_worker = None
        self._extra_graphs = {}
        self._extra_samplers = {}
        self._reporting_ready = False
        self.torch = torch
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
            directory, local_files_only=True, fix_mistral_regex=False
        )
        flint_template = files("rec_cuda").joinpath("flint_chat_template.jinja").read_text()
        if chat_template is not None:
            self.tokenizer.chat_template = (
                flint_template if chat_template == "flint" else Path(chat_template).read_text()
            )
        self._flint_template = self.tokenizer.chat_template == flint_template
        self._normalize_flint_inputs = chat_template is not None and self._flint_template
        self.eos = set(json.loads((directory / "config.json").read_text())["eos_token_id"])
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            capacity = context_limit + 8
            if capacity > 32768:
                capacity = (((capacity + 127) // 128 + 1) // 4 * 4 + 2) * 128
            self.runtime = Target(
                Store(directory),
                capacity,
                torch.float8_e4m3fn,
            )
            for i, layer in enumerate(self.runtime.layers):
                layer.cache.zero_()
                layer.native = Attention(
                    layer, self.identity["kv_scales"][i], 64 if layer.rotary else 128
                )
            buffers.enable(self.runtime)
            self.runtime.seed = torch.zeros((), device="cuda", dtype=torch.uint64)
            self.runtime.draw = torch.zeros((), device="cuda", dtype=torch.int32)
            self.runtime.seen = torch.zeros(
                self.runtime.logits.numel(), device="cuda", dtype=torch.int32
            )
            self.runtime.sampling_params = torch.tensor([0.0, 0.0, 1.0, 0.0], device="cuda")
            self.graphs = {filtered: self._capture(filtered) for filtered in (False, True)}
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        self.startup = {
            "device": torch.cuda.get_device_name(),
            "model_id": self.identity["model_id"],
            "checkpoint_files_sha256": self.identity["checkpoint_files_sha256"],
            "profile_sha256": self.identity["profile_sha256"],
            "load_seconds": time.perf_counter() - started,
            "load_peak_bytes": torch.cuda.max_memory_allocated(),
            "speculative": False,
            "weight_format": "nvfp4",
            "expert_storage_bits": 4,
            "kv_format": "fp8_e4m3",
            "context_limit": context_limit,
            "kv_storage": "append_only_blocks",
            "kv_block_tokens": 65536,
            "chat_template_sha256": hashlib.sha256(
                self.tokenizer.chat_template.encode()
            ).hexdigest(),
        }

    @property
    def constraints(self):
        with self._constraints_lock:
            if self._constraints is None:
                from .grammar import ConstraintCompiler

                self._constraints = ConstraintCompiler(
                    self.tokenizer, enforce_tool_schemas=self.enforce_tool_schemas
                )
            return self._constraints

    def prompt(self, messages, *, tools=None, grammar=None):
        flint = grammar is not None and grammar.kind == "flint"
        if flint and not self._flint_template:
            raise ValueError("Flint grammar requires chat_template='flint'")
        if self._normalize_flint_inputs or flint:
            from .flint_protocol import normalize_messages

            normalized = normalize_messages(messages)
        else:
            normalized = []
            for message in messages:
                message = dict(message)
                if "tool_calls" in message:
                    message["tool_calls"] = [
                        {
                            **call,
                            "function": {
                                **call["function"],
                                "arguments": json.loads(call["function"]["arguments"]),
                            },
                        }
                        for call in message["tool_calls"]
                    ]
                normalized.append(message)
        return self.tokenizer.apply_chat_template(
            normalized, tools=tools, tokenize=True, add_generation_prompt=True, return_dict=False
        )

    def generate(self, messages, sampling, *, grammar=None):

        from .protocol import TextDecoder

        options = {} if grammar is None else {"grammar": grammar}
        events = self.generate_tokens(self.prompt(messages, **options), sampling, **options)
        stops = self.eos if grammar is None else set(grammar.stops)
        decoder = TextDecoder(self.tokenizer)
        try:
            for event in events:
                if "metrics" in event:
                    final = decoder.finish()
                    if final:
                        yield {"text": final}
                    yield event
                elif event["token"] not in stops:
                    delta = decoder.add(event["token"])
                    if delta:
                        yield {"text": delta}
        finally:
            events.close()

    def reset(self):
        self._prefix = PrefixCache()

    def _capture(self, filtered):
        from .sampling import Sampler

        torch, target = self.torch, self.runtime
        target.sample = Sampler(target, filtered=filtered)
        single = target.capture()
        target.position.zero_()
        output = torch.empty(8, device="cuda", dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for i in range(8):
                target.step()
                output[i].copy_(target.token)
        target.position.zero_()
        return {1: (single, None), 8: (graph, output)}

    def _capture_extra(self, filtered, *, grammar, report):
        from .sampling import Sampler

        torch, target = self.torch, self.runtime
        key = (filtered, grammar, report)
        if key in self._extra_graphs:
            return self._extra_graphs[key]
        bridge = self._grammar_worker if grammar else None
        if report and not self._reporting_ready:
            target.argmax_logsumexp = torch.empty_like(target.argmax_values)
            target.token_logprob = torch.empty((), device="cuda", dtype=torch.float32)
            self._reporting_ready = True
        sampler = Sampler(
            target,
            filtered=filtered,
            grammar_mask=None if bridge is None else bridge.mask,
            grammar_token=None if bridge is None else bridge.mailbox,
            grammar_request=None if bridge is None else bridge.request,
            report=report,
        )
        self._extra_samplers[key] = sampler
        graphs = {}
        for count in (1, 8):
            output = (
                torch.empty((count, 2), device="cuda", dtype=torch.float32)
                if report
                else (torch.empty(count, device="cuda", dtype=torch.int32) if count == 8 else None)
            )

            for index in range(count):
                if bridge is not None:
                    bridge.wait()
                sampler(output=output, index=index)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for index in range(count):
                    target.step(sample=False)
                    if bridge is not None:
                        bridge.wait()
                    sampler(output=output, index=index)
            graphs[count] = (graph, output)
        self._extra_graphs[key] = graphs
        return graphs

    def generate_tokens(
        self,
        ids,
        sampling,
        *,
        should_stop=lambda: False,
        packet_size=8,
        grammar=None,
        return_logprobs=False,
    ):
        session = None if grammar is None else grammar.session()
        try:
            yield from self._generate_tokens(
                ids,
                sampling,
                should_stop=should_stop,
                packet_size=packet_size,
                grammar=session,
                return_logprobs=return_logprobs,
            )
        finally:
            if session is not None and self._grammar_worker is not None:
                self.torch.cuda.synchronize()
                self._grammar_worker.close()

    def _generate_tokens(
        self,
        ids,
        sampling,
        *,
        should_stop,
        packet_size,
        grammar,
        return_logprobs,
    ):
        if not ids or len(ids) + sampling.max_tokens > self.context_limit:
            raise ContextLimitError("Prompt plus output allowance exceeds the context limit")
        if any(type(t) is not int or not 0 <= t < self.runtime.logits.numel() for t in ids):
            raise ValueError("Prompt contains an invalid token ID")
        if packet_size not in (1, 8):
            raise ValueError("packet_size must be 1 or 8")
        torch, target = self.torch, self.runtime
        with torch.inference_mode():
            torch.cuda.synchronize()
            started = time.perf_counter()
            filtered = sampling.temperature != 0 and (sampling.top_p < 1 or sampling.top_k > 0)
            graphs = self.graphs[filtered]
            bridge = None
            target.sampling_params.copy_(
                torch.tensor(
                    [
                        sampling.temperature,
                        sampling.presence_penalty,
                        sampling.top_p,
                        sampling.top_k,
                    ],
                    device="cuda",
                )
            )
            if grammar is not None:
                if self._grammar_worker is None:
                    from ._grammar_worker import GrammarWorker

                    self._grammar_worker = GrammarWorker(target.token, target.logits.numel())
                bridge = self._grammar_worker
                bridge.prepare(None)
            if grammar is not None or return_logprobs:
                graphs = self._capture_extra(
                    filtered, grammar=grammar is not None, report=return_logprobs
                )
            if bridge is not None:
                bridge.prepare(grammar)
            target.seed.copy_(torch.tensor(sampling.seed, device="cuda", dtype=torch.uint64))
            target.draw.zero_()
            target.seen.zero_()
            torch.cuda.reset_peak_memory_stats()
            cached, common = self._prefix.restore(ids, target)
            if not cached:
                for layer in target.layers:
                    layer.cache.reset()
                torch.cuda.empty_cache()
            target.position.fill_(cached)
            torch.cuda.synchronize()
            from .prefill import run

            def commit(position):
                if not torch.isfinite(target.logits).all().item():
                    raise FloatingPointError(
                        "The inference engine produced nonfinite prompt logits"
                    )
                self._prefix.commit(ids, position, target)

            committed = (
                cached
                if cached == len(ids)
                else run(target, ids[cached:], cached, should_stop=should_stop, on_commit=commit)
            )
            cancelled = committed != len(ids) or should_stop()
            if not cancelled:
                if not torch.isfinite(target.logits).all().item():
                    raise FloatingPointError(
                        "The inference engine produced nonfinite prompt logits"
                    )
            generated, computed = [], 0
            reason = "cancelled" if cancelled else "length"
            if not cancelled:
                target.position.fill_(len(ids) - 1)
                from .sampling import Sampler

                first_sampler = (
                    self._extra_samplers[(filtered, grammar is not None, return_logprobs)]
                    if grammar is not None or return_logprobs
                    else Sampler(target, filtered=filtered)
                )
                if bridge is not None:
                    bridge.wait()
                first_sampler()
                first = target.token.item()
                first_logprob = target.token_logprob.item() if return_logprobs else None
            torch.cuda.synchronize()
            if bridge is not None:
                bridge.check()
            prefill_end = time.perf_counter()
            first_emitted = None
            packet = [] if cancelled else [first]
            packet_logprobs = [] if cancelled else [first_logprob]
            stops = self.eos if grammar is None else set(grammar.stops)
            try:
                while not cancelled and len(generated) < sampling.max_tokens:
                    for index, token in enumerate(packet):
                        if should_stop():
                            reason = "cancelled"
                            cancelled = True
                            break
                        generated.append(token)
                        if first_emitted is None:
                            first_emitted = time.perf_counter() - started
                        eos = token in stops
                        if eos:
                            reason = "stop"
                        yield {
                            "token": token,
                            "finish_reason": "stop" if eos else None,
                            **({"logprob": packet_logprobs[index]} if return_logprobs else {}),
                        }
                        if eos or len(generated) == sampling.max_tokens:
                            cancelled = True
                            break
                    if cancelled:
                        break
                    size = packet_size if sampling.max_tokens - len(generated) >= packet_size else 1
                    for layer in target.layers:
                        if not layer.rotary:
                            layer.cache.grow(len(ids) + computed + size)
                    graph, buffer = graphs[size]
                    graph.replay()
                    computed += size
                    if return_logprobs:
                        rows = buffer.cpu().tolist()
                        packet = [int(row[0]) for row in rows]
                        packet_logprobs = [row[1] for row in rows]
                    else:
                        packet = [target.token.item()] if size == 1 else buffer.cpu().tolist()
                    if bridge is not None:
                        bridge.check()
            finally:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - prefill_end
            yield {
                "metrics": {
                    "prompt_tokens": len(ids),
                    "cached_prompt_tokens": cached,
                    "common_prefix_tokens": common,
                    "new_prompt_tokens": len(ids) - cached,
                    "prefill_committed_tokens": committed,
                    "shared_kv_bytes": sum(layer.cache.nbytes for layer in target.layers),
                    "shared_kv_allocated_capacity": max(
                        layer.cache.allocated_capacity for layer in target.layers
                    ),
                    "kv_growth_count": max(layer.cache.growth_count for layer in target.layers),
                    "kv_growth_seconds": sum(layer.cache.growth_seconds for layer in target.layers),
                    "prefix_checkpoint_bytes": self._prefix.checkpoint_bytes,
                    "prefix_state_bytes": self._prefix.nbytes - self._prefix.checkpoint_bytes,
                    "prompt_cache_bytes": sum(layer.cache.nbytes for layer in target.layers)
                    + self._prefix.nbytes,
                    "prefill_backend": "layerwise",
                    "generated_tokens": len(generated),
                    "computed_decode_steps": computed,
                    "prefill_seconds": prefill_end - started,
                    "decode_seconds": elapsed,
                    "decode_tokens_per_second": max(0, len(generated) - 1) / elapsed,
                    "time_to_first_token_seconds": first_emitted,
                    "finish_reason": reason,
                    "allocated_bytes": torch.cuda.memory_allocated(),
                    "reserved_bytes": torch.cuda.memory_reserved(),
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    **({} if grammar is None else grammar.metrics()),
                }
            }
