import json
import socket
import struct
import threading
import time
import unittest
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from rec_cuda.engine import Engine, Sampling
from rec_cuda.protocol import StopMatcher, TextDecoder
from test_serving import HTTPFixture


class SamplingTests(unittest.TestCase):
    def test_supported_settings_and_invalid_boundaries(self):
        for temperature in (0, 0.6, 1, 2):
            for penalty in (-2, 0, 2):
                Sampling(
                    temperature=temperature,
                    top_p=0.95,
                    top_k=20,
                    presence_penalty=penalty,
                    seed=2**63 + 1,
                )
        for field, value in [
            ("temperature", float("nan")),
            ("presence_penalty", float("nan")),
            ("top_p", 0),
            ("top_k", -1),
            ("seed", 2**64),
            ("max_tokens", True),
        ]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                Sampling(**{field: value})

    def test_stop_matching_every_boundary_and_overlap(self):
        for word in ("STOP", "aba", "🦊STOP"):
            text = "prefix" + word + "unwanted"
            for size in range(1, len(text) + 1):
                matcher = StopMatcher([word, word + "long"])
                actual = "".join(
                    matcher.feed(text[i : i + size]) for i in range(0, len(text), size)
                )
                actual += matcher.feed("", final=True)
                self.assertEqual(actual, "prefix")
                self.assertTrue(matcher.stopped)
        matcher = StopMatcher(["STOP"])
        self.assertEqual(matcher.feed("helloST"), "hello")
        self.assertEqual(matcher.feed("", final=True), "ST")


class TextDecoderTests(unittest.TestCase):
    def test_long_utf8_stream_has_linear_decode_work(self):
        class ByteTokenizer:
            processed = 0

            def decode(self, ids, **kwargs):
                self.processed += len(ids)
                return bytes(ids).decode("utf-8", errors="replace")

        raw = ("plain text 🦊 中文 <|observation|>\n" * 1024).encode()
        tokenizer = ByteTokenizer()
        decoder = TextDecoder(tokenizer)
        text = "".join(decoder.add(token) for token in raw) + decoder.finish()
        self.assertEqual(text, raw.decode())
        self.assertLessEqual(tokenizer.processed, len(raw) * 4)

        for raw in (bytes(range(256)), b"before\xe2\x82after", b"truncated\xf0\x9f"):
            decoder = TextDecoder(ByteTokenizer())
            text = "".join(decoder.add(token) for token in raw) + decoder.finish()
            self.assertEqual(text, raw.decode("utf-8", errors="replace"))


class FeatureTests(HTTPFixture):
    def test_stop_strings_stream_and_nonstream(self):
        self.model.text = "hello STOP should not appear"
        for stream in (False, True):
            with self.post(
                {
                    "messages": [{"role": "user", "content": "hi"}],
                    "stop": ["STOP"],
                    "stream": stream,
                }
            ) as response:
                raw = response.read().decode()
            if stream:
                chunks = [
                    json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")
                ]
                text = "".join(x["choices"][0]["delta"].get("content", "") for x in chunks)
                self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")
            else:
                result = json.loads(raw)
                text = result["choices"][0]["message"]["content"]
                self.assertEqual(result["choices"][0]["finish_reason"], "stop")
            self.assertEqual(text, "hello ")
            self.assertNotIn("STOP", raw)

    def test_utf8_boundary_and_truncated_final_token(self):
        class ByteTokenizer:
            def decode(self, ids, **kwargs):
                return bytes(ids).decode("utf-8", errors="replace")

        self.model.tokenizer = ByteTokenizer()
        for raw, expected in [
            ("hello 🦊".encode(), "hello 🦊"),
            ("hello 🦊".encode()[:-1], "hello \ufffd"),
        ]:
            self.model.text = "".join(chr(b) for b in raw)
            for stream in (False, True):
                with self.post(
                    {"messages": [{"role": "user", "content": "hi"}], "stream": stream}
                ) as response:
                    data = response.read().decode()
                if stream:
                    chunks = [
                        json.loads(line[6:])
                        for line in data.splitlines()
                        if line.startswith("data: {")
                    ]
                    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                else:
                    text = json.loads(data)["choices"][0]["message"]["content"]
                self.assertEqual(text, expected)
            events = list(
                Engine.generate(self.model, [{"role": "user", "content": "hi"}], Sampling())
            )
            self.assertEqual(
                "".join(event["text"] for event in events if "text" in event), expected
            )
            self.assertIn("metrics", events[-1])

    def test_sampling_forwarded(self):
        original = self.model.generate_tokens
        settings = []

        def generate(ids, sampling, **kwargs):
            settings.append(sampling)
            yield from original(ids, sampling, **kwargs)

        self.model.generate_tokens = generate
        with self.post(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "presence_penalty": -1,
                "seed": 2**63 + 17,
            }
        ) as response:
            self.assertEqual(response.status, 200)
        self.assertEqual(
            (settings[0].top_p, settings[0].top_k, settings[0].presence_penalty, settings[0].seed),
            (0.95, 20, -1, 2**63 + 17),
        )

    def controlled(self):
        original = self.model.generate_tokens
        started, release, cancelled = threading.Event(), threading.Event(), threading.Event()
        lock = threading.Lock()
        counts = {"active": 0, "peak": 0, "calls": 0}

        def generate(ids, sampling, *, should_stop):
            with lock:
                counts["active"] += 1
                counts["calls"] += 1
                counts["peak"] = max(counts["peak"], counts["active"])
                first = counts["calls"] == 1
            try:
                if first:
                    started.set()
                    while not release.wait(0.01):
                        if should_stop():
                            cancelled.set()
                            break
                yield from original(ids, sampling, should_stop=should_stop)
            finally:
                with lock:
                    counts["active"] -= 1

        self.model.generate_tokens = generate
        return started, release, cancelled, counts

    def request(self):
        with self.post({"messages": [{"role": "user", "content": "hi"}]}) as response:
            return json.load(response)

    def wait_queued(self, count):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with self.server.admission.condition:
                if len(self.server.admission.waiters) == count:
                    return
            time.sleep(0.01)
        self.fail(f"{count} requests did not queue")

    def test_capacity_serialization_and_recovery(self):
        started, release, _, counts = self.controlled()
        with ThreadPoolExecutor(max_workers=9) as pool:
            first = pool.submit(self.request)
            self.assertTrue(started.wait(3))
            queued = [pool.submit(self.request) for _ in range(8)]
            self.wait_queued(8)
            try:
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.request()
                self.assertEqual(error.exception.code, 429)
            finally:
                release.set()
            for result in [first, *queued]:
                self.assertEqual(
                    result.result(timeout=5)["choices"][0]["message"]["content"], "answer"
                )
        self.assertEqual(counts["peak"], 1)
        self.assertEqual(counts["calls"], 9)
        self.request()

    def test_shutdown_cancels_active_and_wakes_waiters(self):
        started, release, cancelled, _ = self.controlled()
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.request)
            self.assertTrue(started.wait(3))
            second = pool.submit(self.request)
            self.wait_queued(1)
            self.server.stopping.set()
            try:
                self.assertTrue(cancelled.wait(3))
                with self.assertRaises(urllib.error.HTTPError) as error:
                    second.result(timeout=3)
                self.assertEqual(error.exception.code, 503)
                first.result(timeout=3)
            finally:
                release.set()
        self.server.admission.wait()

    def test_queued_disconnect_skips_generation(self):
        self.queued_disconnect(reset=False)

    def test_queued_reset_skips_generation(self):
        self.queued_disconnect(reset=True)

    def queued_disconnect(self, *, reset):
        started, release, _, counts = self.controlled()
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.request)
            self.assertTrue(started.wait(3))
            connection = socket.create_connection(self.server.server_address)
            body = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()
            connection.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test-key\r\nContent-Length: "
                + str(len(body)).encode()
                + b"\r\n\r\n"
                + body
            )
            self.wait_queued(1)
            if reset:
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            connection.close()
            self.wait_queued(0)
            release.set()
            first.result(timeout=3)
        self.assertEqual(counts["calls"], 1)
        if reset:
            self.request()

    def test_fifo_request_order(self):
        started, release, _, _ = self.controlled()
        original = self.model.generate_tokens
        order = []

        def ordered(ids, sampling, **kwargs):
            order.append(sampling.seed)
            yield from original(ids, sampling, **kwargs)

        self.model.generate_tokens = ordered

        def request(seed):
            with self.post(
                {"messages": [{"role": "user", "content": "hi"}], "seed": seed}
            ) as response:
                return response.read()

        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(request, 0)]
            self.assertTrue(started.wait(3))
            for i in range(1, 4):
                futures.append(pool.submit(request, i))
                self.wait_queued(i)
            release.set()
            for future in futures:
                future.result(timeout=5)
        self.assertEqual(order, [0, 1, 2, 3])

    def test_failed_request_releases_owner(self):
        original = self.model.generate_tokens

        def failed(*args, **kwargs):
            raise RuntimeError("controlled generation failure")
            yield

        self.model.generate_tokens = failed
        with self.assertLogs(level="ERROR"), self.assertRaises(urllib.error.HTTPError) as error:
            self.request()
        self.assertEqual(error.exception.code, 500)
        self.model.generate_tokens = original
        self.assertEqual(self.request()["choices"][0]["message"]["content"], "answer")
