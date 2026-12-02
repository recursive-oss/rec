import hmac
import itertools
import json
import logging
import select
import socket
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rec.common.anthropic import (
    MessageEventStream,
    anthropic_error,
    chat_to_message,
    messages_to_chat,
)
from rec.common.serving import GRAMMAR

from .admission import Admission
from .engine import ContextLimitError, Sampling
from .metrics import record
from .protocol import Parser, StopMatcher, TextDecoder, parse_flint_tool, parse_tool

REQUEST_FIELDS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "top_k",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "store",
    "min_p",
    "stop",
    "grammar",
    "input_ids",
    "ebnf",
    "stop_token_ids",
    "ignore_eos",
    "skip_special_tokens",
    "no_stop_trim",
    "return_meta_info",
    "parallel_tool_calls",
    "repetition_penalty",
}


def prepare(engine, body, defaults, *, grammar_mode=GRAMMAR):
    body = {key: value for key, value in body.items() if key in REQUEST_FIELDS}
    if body.get("model", "flint") != "flint":
        raise ValueError("The served model is flint")
    for name in ("frequency_penalty", "min_p"):
        if body.get(name, 0) != 0:
            raise ValueError(f"Nonzero {name} is unsupported")
    if type(body.get("logprobs", False)) is not bool:
        raise ValueError("logprobs must be a boolean")
    if body.get("logprobs", False) and body.get("stream", False):
        raise ValueError("Token logprobs require stream=false")
    if body.get("repetition_penalty", 1) != 1:
        raise ValueError("Only neutral repetition_penalty=1 is supported")
    if body.get("store", False) is not False:
        raise ValueError("Stored completions are unsupported")
    if body.get("tool_choice", "auto") not in ("auto", "none"):
        raise ValueError("tool_choice must be auto or none")
    if body.get("stream_options") not in (None, {"include_usage": True}):
        raise ValueError("stream_options must be {include_usage: true}")
    mode = body.get("grammar", grammar_mode)
    if mode not in ("none", "flint"):
        raise ValueError("grammar must be none or flint")
    if mode == "flint" and body.get("stop"):
        raise ValueError("Flint grammar cannot be combined with custom stop strings")
    if "parallel_tool_calls" in body and type(body["parallel_tool_calls"]) is not bool:
        raise ValueError("parallel_tool_calls must be a boolean")
    if body.get("parallel_tool_calls") is False:
        raise ValueError("parallel_tool_calls=false is not supported")
    requested_stops = body.get("stop_token_ids")
    if requested_stops is not None and (
        not isinstance(requested_stops, list)
        or any(type(token) is not int for token in requested_stops)
        or (requested_stops and set(requested_stops) != engine.eos)
    ):
        raise ValueError("stop_token_ids must match the model's EOS/user/observation stops")
    for key in ("ignore_eos", "skip_special_tokens"):
        if body.get(key, False) is not False:
            raise ValueError(f"{key}=true is not supported by the native protocol")
    no_stop_trim = body.get("no_stop_trim", False)
    if type(no_stop_trim) is not bool or (no_stop_trim and mode != "flint"):
        raise ValueError("no_stop_trim=true requires the Flint session protocol")
    if "ebnf" in body and mode != "flint":
        raise ValueError("The session EBNF field requires grammar=flint")
    if body.get("return_meta_info", False) and (
        body["return_meta_info"] is not True
        or not body.get("logprobs", False)
        or body.get("stream", False)
    ):
        raise ValueError("return_meta_info requires logprobs=true and stream=false")
    stop = body.get("stop")
    if stop is not None:
        words = [stop] if isinstance(stop, str) else stop
        if not isinstance(words, list) or any(
            not isinstance(word, str) or not word for word in words
        ):
            raise ValueError("stop must be a nonempty string or a list of nonempty strings")
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    messages = [dict(message) for message in messages]
    for message in messages:
        if message["role"] not in ("system", "developer", "user", "assistant", "tool"):
            raise ValueError("Unsupported message role")
        if isinstance(message.get("content"), list):
            if any(part["type"] != "text" for part in message["content"]):
                raise ValueError("Only text content is supported")
            message["content"] = "".join(part["text"] for part in message["content"])
        if "reasoning" in message and "reasoning_content" in message:
            raise ValueError("Use one reasoning field per message")
        if engine._flint_template:
            if "reasoning" in message:
                message["reasoning_content"] = message.pop("reasoning")
        elif "reasoning_content" in message:
            message["reasoning"] = message.pop("reasoning_content")
    tools = body.get("tools") if body.get("tool_choice", "auto") == "auto" else None
    constraint = None
    if mode == "flint":
        if "input_ids" not in body and not engine._flint_template:
            raise ValueError("Flint grammar requires --chat-template flint")
        try:
            constraint = engine.constraints.tools(tools)
        except RuntimeError as error:
            raise ValueError(f"Grammar compilation failed: {error}") from error
        if "ebnf" in body and body["ebnf"] != engine.constraints.tool_ebnf(tools):
            raise ValueError("Session EBNF must match the request's Flint tool grammar")
    if "input_ids" in body:
        ids = body["input_ids"]
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(token) is not int or not 0 <= token < 150144 for token in ids)
        ):
            raise ValueError("input_ids must contain valid Flint vocabulary IDs")
    else:
        options = {} if constraint is None else {"grammar": constraint}
        ids = engine.prompt(messages, tools=tools, **options)
    remaining = engine.context_limit - len(ids)
    if remaining < 1:
        raise ContextLimitError("Prompt fills the configured context")
    requested = body.get("max_completion_tokens")
    if requested is None:
        requested = body.get("max_tokens")
    if requested is None:
        requested = remaining
    if type(requested) is not int or requested < 1:
        raise ValueError("Output token limit must be a positive integer")
    sampling = Sampling(
        temperature=body.get("temperature", defaults.temperature),
        top_p=body.get("top_p", defaults.top_p),
        top_k=body.get("top_k", defaults.top_k),
        max_tokens=min(requested, remaining),
        seed=body.get("seed", defaults.seed),
        presence_penalty=body.get("presence_penalty", defaults.presence_penalty),
    )
    return ids, sampling, tools or [], constraint


def make_server(
    engine,
    address,
    metrics_path,
    *,
    defaults=Sampling(),
    api_key=None,
    grammar_mode=GRAMMAR,
):
    if address[0] != "127.0.0.1":
        raise ValueError("Serve on loopback only")
    admission = Admission()
    stopping = threading.Event()
    ignored_fields = set()
    ignored_fields_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            logging.info(format, *args)

        def reply(self, status, value):
            if self.route() == "/v1/messages":
                if "choices" in value:
                    value = chat_to_message(
                        value,
                        stop_sequences=self.stop_sequences,
                        include_thinking=self.include_thinking,
                    )
                elif "error" in value:
                    value = anthropic_error(status, value["error"]["message"])
            data = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def route(self):
            return self.path.split("?", 1)[0]

        def authenticated(self):
            if api_key is None or hmac.compare_digest(
                self.headers.get("Authorization", "").encode(), ("Bearer " + api_key).encode()
            ):
                return True
            if self.route() == "/v1/messages" and hmac.compare_digest(
                self.headers.get("x-api-key", "").encode(), api_key.encode()
            ):
                return True
            self.close_connection = True
            self.reply(401, {"error": {"message": "Invalid or missing bearer token"}})
            return False

        def disconnected(self):
            readable, _, _ = select.select([self.connection], [], [], 0)
            try:
                return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
            except ConnectionResetError:
                return True

        def do_GET(self):
            if not self.authenticated():
                return
            if self.path == "/health":
                self.reply(
                    503 if stopping.is_set() else 200,
                    {
                        "status": "stopping" if stopping.is_set() else "ready",
                        "busy": admission.active,
                        "speculative": False,
                    },
                )
            elif self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [{"id": "flint", "object": "model"}]})
            else:
                self.reply(404, {"error": {"message": "Unknown endpoint"}})

        def do_POST(self):
            if not self.authenticated():
                return
            if self.route() not in ("/v1/chat/completions", "/v1/messages"):
                self.close_connection = True
                self.reply(404, {"error": {"message": "Unknown endpoint"}})
                return
            try:
                size = int(self.headers["Content-Length"])
                if not 0 < size <= 8 * 1024**2:
                    raise ValueError("Request must be between 1 byte and 8 MiB")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Request body must be an object")
                unknown = set()
                if self.route() == "/v1/messages":
                    body, unknown, self.include_thinking = messages_to_chat(body)
                    self.stop_sequences = tuple(body.get("stop") or ())
                unknown |= set(body) - REQUEST_FIELDS
                with ignored_fields_lock:
                    for field in sorted(unknown - ignored_fields):
                        logging.warning("Ignoring unsupported request field %r", field)
                    ignored_fields.update(unknown)
                body = {key: value for key, value in body.items() if key in REQUEST_FIELDS}
                ids, sampling, tools, constraint = prepare(
                    engine, body, defaults, grammar_mode=grammar_mode
                )
            except (ValueError, KeyError, TypeError) as error:
                self.close_connection = True
                self.reply(400, {"error": {"message": str(error)}})
                return
            if self.route() == "/v1/messages" and body.get("stream", False):
                self.wfile = MessageEventStream(
                    self.wfile,
                    input_tokens=len(ids),
                    stop_sequences=self.stop_sequences,
                    include_thinking=self.include_thinking,
                )
            if stopping.is_set():
                self.reply(503, {"error": {"message": "Server is stopping"}})
                return
            if not admission.slots.acquire(blocking=False):
                self.reply(429, {"error": {"message": "Generation queue is full"}})
                return
            self.response_started = False
            acquired = False
            try:
                acquired = admission.acquire(lambda: stopping.is_set() or self.disconnected())
                if not acquired:
                    self.close_connection = True
                    if not self.disconnected():
                        self.reply(503, {"error": {"message": "Server is stopping"}})
                    return
                self.complete(body, ids, sampling, tools, constraint)
            except (RuntimeError, FloatingPointError, ValueError) as error:
                logging.exception("Generation failed")
                if self.response_started:
                    self.wfile.write(
                        b"data: "
                        + json.dumps({"error": {"message": str(error)}}).encode()
                        + b"\n\n"
                    )
                    self.wfile.flush()
                else:
                    self.reply(500, {"error": {"message": str(error)}})
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                logging.info("Client disconnected; generation cancelled")
            finally:
                if acquired:
                    admission.release()
                admission.slots.release()

        def complete(self, body, ids, sampling, tools, constraint):
            identity, created = "chatcmpl-" + uuid.uuid4().hex, int(time.time())
            streaming = body.get("stream", False)
            base = {"id": identity, "created": created, "model": "flint"}

            def send(delta, finish=None):
                event = {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()

            prompt_text = engine.tokenizer.decode(ids, skip_special_tokens=False)
            parser = Parser(
                reasoning=prompt_text.rfind("<think>") > prompt_text.rfind("</think>"),
                tools=tools,
                tool_parser=parse_flint_tool if constraint is not None else parse_tool,
            )
            stop = body.get("stop", [])
            matcher = StopMatcher([stop] if isinstance(stop, str) else stop or [])
            decoder = TextDecoder(engine.tokenizer)
            message = {"role": "assistant", "content": ""}

            def publish(deltas):
                for delta in deltas:
                    if "tool_calls" in delta:
                        calls = [
                            {k: v for k, v in call.items() if k != "index"}
                            for call in delta["tool_calls"]
                        ]
                        message.setdefault("tool_calls", []).extend(calls)
                    else:
                        for key, text in delta.items():
                            message[key] = message.get(key, "") + text
                    if streaming:
                        send(delta)

            options = {} if constraint is None else {"grammar": constraint}
            if body.get("logprobs", False):
                options["return_logprobs"] = True
            stops = engine.eos if constraint is None else set(constraint.stops)
            token_logprobs = []
            events = engine.generate_tokens(
                ids,
                sampling,
                should_stop=lambda: stopping.is_set() or self.disconnected() or matcher.stopped,
                **options,
            )
            try:
                first = next(events)
                if streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                self.response_started = streaming
                if streaming:
                    send({"role": "assistant"})
                for event in itertools.chain([first], events):
                    if "metrics" in event:
                        metrics = event["metrics"]
                        break
                    if body.get("logprobs", False):
                        token_logprobs.append(
                            {
                                "id": event["token"],
                                "logprob": event["logprob"],
                                "token": engine.tokenizer.decode(
                                    [event["token"]], skip_special_tokens=False
                                ),
                                "bytes": None,
                                "top_logprobs": [],
                            }
                        )
                    if event["token"] in stops:
                        continue
                    publish(parser.feed(matcher.feed(decoder.add(event["token"]))))
                publish(parser.feed(matcher.feed(decoder.finish(), final=True), final=True))
            finally:
                events.close()
            finish = (
                "tool_calls"
                if parser.tool_count
                else ("stop" if matcher.stopped else metrics["finish_reason"])
            )
            metrics["cancelled"] = metrics["finish_reason"] == "cancelled"
            if finish == "cancelled":
                finish = "stop"
            metrics["finish_reason"] = finish
            usage = {
                "prompt_tokens": len(ids),
                "completion_tokens": metrics["generated_tokens"],
                "total_tokens": len(ids) + metrics["generated_tokens"],
                "prompt_tokens_details": {"cached_tokens": metrics["cached_prompt_tokens"]},
            }
            record(metrics_path, engine.identity["model_id"], sampling, metrics)
            if streaming:
                send({}, finish)
                if body.get("stream_options") == {"include_usage": True}:
                    self.wfile.write(
                        b"data: "
                        + json.dumps(
                            {
                                **base,
                                "object": "chat.completion.chunk",
                                "choices": [],
                                "usage": usage,
                            }
                        ).encode()
                        + b"\n\n"
                    )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                choice = {"index": 0, "message": message, "finish_reason": finish}
                if body.get("logprobs", False):
                    choice["logprobs"] = {"content": token_logprobs}
                    if body.get("return_meta_info", False):
                        choice["meta_info"] = {
                            "output_token_logprobs": [
                                [entry["logprob"], entry["id"], None] for entry in token_logprobs
                            ],
                            "completion_tokens": len(token_logprobs),
                        }
                self.reply(
                    200,
                    {
                        **base,
                        "object": "chat.completion",
                        "choices": [choice],
                        "usage": usage,
                    },
                )

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    server.admission = admission
    server.stopping = stopping
    return server
