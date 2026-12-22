import json
import errno
import threading
import time
import unittest
import urllib.request
from types import SimpleNamespace
from unittest.mock import Mock, patch
from mana_engine.serving.server import ChatService, make_server, serve
from mana_engine.core.residency import ResidencyPolicy


class FakeEngine:
    context = 128
    provenance = {"backend": "test", "retention": "none"}

    def __init__(self):
        self.running, self.peak = 0, 0
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(self, messages, tokens):
        self.running += 1
        self.peak = max(self.peak, self.running)
        self.started.set()
        self.release.wait(3)
        self.running -= 1
        return dict(text="巴黎", prompt_token_ids=[1, 2], generated_token_ids=[3, 4], output_tokens=2,
                    output_includes_eos=True, ttft_ms=5, request_wall_ms=10, decode_tokens_per_second=20)


class ServiceTests(unittest.TestCase):
    body = {"model": "mana_engine-qwen", "messages": [{"role": "user", "content": "法国首都？"}], "max_tokens": 8}

    def startup_args(self):
        return SimpleNamespace(strategy="cache", max_queued=2, ledger=None,
                               host="127.0.0.1", port=8000, api_key=None,
                               ram_cache_gib=8, gpu_cache_gib=8, engine_log="unused.engine.log")

    def test_bind_failure_precedes_model_loading(self):
        for code, reason in ((errno.EACCES, "reserved"), (errno.EADDRINUSE, "already in use")):
            with self.subTest(code=code), patch("mana_engine.serving.server.ThreadingHTTPServer", side_effect=OSError(code, "bind failed")), \
                    patch("mana_engine.adapters.qwen.qwen_cli.executor") as executor:
                with self.assertRaisesRegex(RuntimeError, reason) as caught:
                    serve(self.startup_args())
                self.assertIn("127.0.0.1:8000", str(caught.exception))
                self.assertIn("--port", str(caught.exception))
                executor.assert_not_called()

    def test_engine_startup_failure_releases_listener(self):
        server = Mock()
        with patch("mana_engine.serving.server.make_server", return_value=server), \
                patch("mana_engine.adapters.qwen.qwen_cli.executor", side_effect=RuntimeError("engine failed")), \
                patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError, "engine failed"):
                serve(self.startup_args())
        server.serve_forever.assert_not_called()
        server.server_close.assert_called_once()

    def test_service_starts_only_after_engine_ready_and_closes_resources(self):
        server, engine = Mock(), Mock()
        server.server_address = ("127.0.0.1", 18080)
        order = []
        def bind(service, *args):
            self.assertIsNone(service.engine)
            self.assertFalse(service.healthy)
            order.append("bind")
            def run(**kwargs):
                self.assertIs(service.engine, engine)
                self.assertTrue(service.healthy)
                order.append("serve")
                raise KeyboardInterrupt()
            server.serve_forever.side_effect = run
            return server
        def load(*args):
            order.append("load")
            return engine
        with patch("mana_engine.serving.server.make_server", side_effect=bind), \
                patch("mana_engine.adapters.qwen.qwen_cli.executor", side_effect=load), patch("builtins.print"):
            serve(self.startup_args())
        self.assertEqual(order, ["bind", "load", "serve"])
        server.server_close.assert_called_once()
        engine.close.assert_called_once()

    def test_capacity_is_bounded_and_native_calls_are_serial(self):
        engine = FakeEngine()
        service = ChatService(engine, max_queued=1)
        results = []
        first = threading.Thread(target=lambda: results.append(service.complete(self.body)))
        first.start()
        self.assertTrue(engine.started.wait(2))
        second = threading.Thread(target=lambda: results.append(service.complete(self.body)))
        second.start()
        deadline = time.monotonic() + 2
        # Wait until the second caller owns the remaining capacity, without invoking generation.
        while service.capacity._value and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertEqual(service.complete(self.body)[0], 503)
        engine.release.set()
        first.join(3); second.join(3)
        self.assertFalse(first.is_alive() or second.is_alive())
        self.assertEqual([code for code, _ in results], [200, 200])
        self.assertEqual(engine.peak, 1)

    def test_rejects_unsupported_and_malformed_requests(self):
        service = ChatService(FakeEngine())
        for body in ([], {}, dict(self.body, stream=True), dict(self.body, temperature=.7),
                     dict(self.body, max_tokens=True), dict(self.body, tools=[]),
                     dict(self.body, messages=[{"role": "user", "content": []}])):
            with self.assertRaises(ValueError):
                service.validate(body)

    def test_real_http_models_chat_and_authentication(self):
        engine = FakeEngine(); engine.release.set()
        server = make_server(ChatService(engine), port=0, api_key="test-key")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = "http://127.0.0.1:%d" % server.server_address[1]
        try:
            for path in ("/", "/index.html", "/i18n.js"):
                with self.assertRaises(urllib.error.HTTPError) as retired:
                    urllib.request.urlopen(base + path, timeout=3)
                self.assertEqual(retired.exception.code, 404)
            request = urllib.request.Request(base + "/v1/models", headers={"Authorization": "Bearer test-key"})
            with urllib.request.urlopen(request, timeout=3) as response:
                self.assertEqual(json.load(response)["data"][0]["id"], "mana_engine-qwen")
            request = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(self.body).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"})
            with urllib.request.urlopen(request, timeout=3) as response:
                result = json.load(response)
            self.assertEqual(result["choices"][0]["message"]["content"], "巴黎")
            self.assertEqual(result["usage"]["total_tokens"], 4)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + "/health", timeout=3)
            self.assertEqual(caught.exception.code, 401)
        finally:
            server.shutdown(); server.server_close(); thread.join(3)

    def test_generation_failures_release_capacity_and_distinguish_bad_input(self):
        for error, healthy in ((ValueError("context exceeded"), True), (RuntimeError("native process exited"), False)):
            with self.subTest(error=type(error).__name__):
                engine = FakeEngine()
                def fail(messages, tokens):
                    raise error
                engine.generate = fail
                service = ChatService(engine, max_queued=0)
                with self.assertRaises(type(error)):
                    service.complete(self.body)
                self.assertEqual(service.healthy, healthy)
                self.assertTrue(service.capacity.acquire(blocking=False))
                service.capacity.release()
                if not healthy:
                    self.assertEqual(service.complete(self.body)[0], 503)

    def test_interrupted_generation_marks_shared_executor_unavailable(self):
        engine = FakeEngine()
        def interrupted(*args):
            raise KeyboardInterrupt()
        engine.generate = interrupted
        service = ChatService(engine)
        with self.assertRaises(KeyboardInterrupt):
            service.complete(self.body)
        self.assertFalse(service.healthy)
        self.assertEqual(service.complete(self.body)[0], 503)


class ResidencyTests(unittest.TestCase):
    def test_presence_byte_budget_handoff_and_request_reset(self):
        sizes = {(0, 0): 8, (0, 1): 8, (1, 0): 16, (1, 1): 16}
        policy = ResidencyPolicy(sizes, 2, 2, 24, retention="presence", fraction=.5, alpha=1.)
        policy.observe(0, 10, {(0, 0): 1, (0, 1): 9})
        self.assertEqual(policy.preferred, {(0, 0)})
        policy.observe(0, 10, {(0, 1): 10})
        self.assertEqual(policy.preferred, {(0, 1)})
        policy.begin_decode(); self.assertFalse(policy.preferred)
        policy.reset(); self.assertFalse(policy.rates)

    def test_frequency_history_survives_eviction_and_lru_separates(self):
        sizes = {(0, i): 8 for i in range(3)}
        for mode in ("lru", "lfu"):
            policy = ResidencyPolicy(sizes, 1, 3, 16, eviction=mode)
            for key in (0, 1, 0, 0, 1):
                policy.touch((0, key))
            first = policy.score((0, 0), lambda k: 0)
            second = policy.score((0, 1), lambda k: 0)
            self.assertEqual(first < second, mode == "lru")


if __name__ == "__main__":
    unittest.main()
