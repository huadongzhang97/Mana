import argparse
import copy
import io
import json
import subprocess
import sys
import tempfile
import threading
import urllib.request
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mana_engine.serving.chat import native_chat, session
from mana_engine.adapters.qwen.qwen_cli import add_commands, run_command
from mana_engine.serving.server import ChatService, make_server


class RecordingEngine:
    context = 4096
    provenance = {"backend": "test"}

    def __init__(self, error=None):
        self.requests = []
        self.closed = False
        self.error = error
        self.clear_count = 0

    def clear_prompt_cache(self):
        self.clear_count += 1

    def generate(self, messages, tokens):
        self.requests.append((copy.deepcopy(messages), tokens))
        if self.error:
            raise self.error
        return dict(text="reply-%d" % len(self.requests), prompt_token_ids=[1, 2],
                    generated_token_ids=[3, 4], output_tokens=2, output_includes_eos=True,
                    ttft_ms=5, request_wall_ms=10, decode_tokens_per_second=20,
                    request_expert_read_bytes=1024, backend="test")

    def close(self):
        self.closed = True


class ChatTests(unittest.TestCase):
    def arguments(self, *extra):
        parser = argparse.ArgumentParser()
        add_commands(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(["qwen-chat", *extra])
        args.ledger = None
        return args

    def test_chat_defaults_and_command_dispatch(self):
        args = self.arguments()
        self.assertEqual((args.ram_cache_gib, args.gpu_cache_gib), (8, None))
        self.assertEqual(args.tokens, 128)
        self.assertFalse(args.serve)
        with patch("mana_engine.serving.chat.native_chat") as chat:
            run_command(args)
        chat.assert_called_once_with(args)

    def test_one_load_multiturn_clear_metrics_ledger_and_quit(self):
        engine = RecordingEngine()
        args = self.arguments("--tokens", "8", "--system", "helpful")
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            args.ledger = str(Path(directory) / "requests.jsonl")
            with patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine) as load, \
                    patch("mana_engine.serving.server.make_server", side_effect=AssertionError("chat must not bind a port")), \
                    patch("builtins.input", side_effect=["", "first", "second", "/clear", "third", "/quit"]), \
                    redirect_stdout(output):
                native_chat(args)
            records = [json.loads(line) for line in Path(args.ledger).read_text().splitlines()]
        load.assert_called_once()
        self.assertTrue(engine.closed)
        system = {"role": "system", "content": "helpful"}
        first = {"role": "user", "content": "first"}
        self.assertEqual(engine.requests[0], ([system, first], 8))
        self.assertEqual(engine.requests[1], ([system, first, {"role": "assistant", "content": "reply-1"},
                                               {"role": "user", "content": "second"}], 8))
        self.assertEqual(engine.requests[2], ([system, {"role": "user", "content": "third"}], 8))
        self.assertEqual(len(records), 3)
        self.assertTrue(all(record["output_tokens"] == 2 for record in records))
        self.assertIn("TTFT", output.getvalue())
        self.assertIn("History cleared", output.getvalue())
        self.assertEqual(engine.clear_count, 1)

    def test_clear_waits_for_shared_generation(self):
        engine = RecordingEngine()
        service = ChatService(engine, max_queued=1)
        started, release, cleared = threading.Event(), threading.Event(), threading.Event()
        errors, order = [], []
        original_generate = engine.generate
        def generate(*args):
            started.set()
            if not release.wait(3):
                raise RuntimeError('test generation timed out')
            result = original_generate(*args)
            order.append('generated')
            return result
        def clear():
            order.append('cleared')
            cleared.set()
        engine.generate, engine.clear_prompt_cache = generate, clear
        def request():
            try:
                service.complete(dict(messages=[dict(role='user', content='first')], max_tokens=8))
            except BaseException as error:
                errors.append(error)
        def reset():
            try:
                service.clear_prompt_cache()
            except BaseException as error:
                errors.append(error)
        worker = threading.Thread(target=request)
        resetting = threading.Thread(target=reset)
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            resetting.start()
            self.assertFalse(cleared.wait(.05))
        finally:
            release.set()
            worker.join(3)
            if resetting.ident is not None:
                resetting.join(3)
        self.assertFalse(worker.is_alive())
        self.assertFalse(resetting.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(order, ['generated', 'cleared'])

    def test_clear_failure_marks_executor_unavailable_and_releases_capacity(self):
        engine = RecordingEngine()
        service = ChatService(engine, max_queued=0)
        with patch.object(engine, 'clear_prompt_cache', side_effect=RuntimeError('reset failed')):
            with self.assertRaisesRegex(RuntimeError, 'reset failed'):
                service.clear_prompt_cache()
        self.assertFalse(service.healthy)
        self.assertTrue(service.capacity.acquire(blocking=False))
        service.capacity.release()
        status, _ = service.complete(dict(messages=[dict(role='user', content='after')], max_tokens=8))
        self.assertEqual(status, 503)

    def test_rejected_turn_does_not_enter_history(self):
        seen = []
        def complete(messages):
            seen.append(copy.deepcopy(messages))
            if messages[-1]["content"] == "too long":
                raise ValueError("context exceeded")
            return {"choices": [{"message": {"content": "answer"}}]}
        with patch("builtins.input", side_effect=["first", "too long", "retry", "/quit"]), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            session(complete)
        self.assertEqual(seen[2], [{"role": "user", "content": "first"},
                                   {"role": "assistant", "content": "answer"},
                                   {"role": "user", "content": "retry"}])

    def test_eof_and_interrupt_release_native_engine(self):
        for signal in (EOFError(), KeyboardInterrupt()):
            engine = RecordingEngine()
            with self.subTest(signal=type(signal).__name__), \
                    patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine), \
                    patch("builtins.input", side_effect=signal), redirect_stdout(io.StringIO()):
                native_chat(self.arguments())
            self.assertTrue(engine.closed)
            self.assertFalse(engine.requests)

    def test_native_failure_releases_engine_and_propagates(self):
        engine = RecordingEngine(RuntimeError("native process exited"))
        with patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine), \
                patch("builtins.input", return_value="first"), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "native process exited"):
                native_chat(self.arguments())
        self.assertTrue(engine.closed)
        self.assertEqual(len(engine.requests), 1)

    def test_single_prompt_exits_without_reading_input(self):
        engine = RecordingEngine()
        with patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine), \
                patch("builtins.input", side_effect=AssertionError("single prompt must not ask for input")), \
                redirect_stdout(io.StringIO()):
            native_chat(self.arguments("--prompt", "first"))
        self.assertTrue(engine.closed)
        self.assertEqual(engine.requests[0][0], [{"role": "user", "content": "first"}])

    def test_standalone_http_client_still_runs_outside_project_directory(self):
        engine = RecordingEngine()
        server = make_server(ChatService(engine), port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        client = Path(__file__).resolve().parents[1] / "scripts/chat_client.py"
        try:
            with tempfile.TemporaryDirectory() as directory:
                result = subprocess.run([sys.executable, "-X", "utf8", str(client), "--url",
                                         "http://127.0.0.1:%d" % server.server_address[1],
                                         "--prompt", "first", "--tokens", "8"],
                                        cwd=directory, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("reply-1", result.stdout)
            self.assertIn("TTFT", result.stdout)
            self.assertEqual(engine.requests, [([{"role": "user", "content": "first"}], 8)])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)

    def test_invalid_token_budget_fails_before_loading(self):
        for tokens in ("0", "4097"):
            with self.subTest(tokens=tokens), patch("mana_engine.adapters.qwen.qwen_cli.executor") as load:
                with self.assertRaises(ValueError):
                    native_chat(self.arguments("--tokens", tokens))
                load.assert_not_called()

    def test_combined_chat_shares_engine_with_api_and_releases_port(self):
        engine = RecordingEngine()
        args = self.arguments("--serve", "--port", "0", "--tokens", "8")
        servers, inputs = [], iter(["local", "/quit"])
        def bind(*arguments):
            server = make_server(*arguments)
            servers.append(server)
            return server
        def terminal_input(prompt):
            if not engine.requests:
                base = "http://127.0.0.1:%d" % servers[0].server_address[1]
                with self.assertRaises(urllib.error.HTTPError) as retired:
                    urllib.request.urlopen(base + "/", timeout=3)
                self.assertEqual(retired.exception.code, 404)
                request = urllib.request.Request(base + "/v1/chat/completions",
                    data=json.dumps({"messages": [{"role": "user", "content": "remote"}], "max_tokens": 8}).encode(),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=3) as response:
                    self.assertEqual(json.load(response)["choices"][0]["message"]["content"], "reply-1")
            return next(inputs)
        with patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine) as load, \
                patch("mana_engine.serving.server.make_server", side_effect=bind), \
                patch("builtins.input", side_effect=terminal_input), redirect_stdout(io.StringIO()):
            native_chat(args)
        load.assert_called_once()
        self.assertTrue(engine.closed)
        self.assertEqual([messages[0]["content"] for messages, _ in engine.requests], ["remote", "local"])
        self.assertEqual(servers[0].socket.fileno(), -1)

    def test_combined_bind_failure_precedes_model_loading(self):
        with patch("mana_engine.serving.server.make_server", side_effect=RuntimeError("port reserved")), \
                patch("mana_engine.adapters.qwen.qwen_cli.executor") as load:
            with self.assertRaisesRegex(RuntimeError, "port reserved"):
                native_chat(self.arguments("--serve"))
        load.assert_not_called()

    def test_combined_engine_startup_failure_releases_listener(self):
        servers = []
        def bind(*arguments):
            server = make_server(*arguments)
            servers.append(server)
            return server
        with patch("mana_engine.serving.server.make_server", side_effect=bind), \
                patch("mana_engine.adapters.qwen.qwen_cli.executor", side_effect=RuntimeError("engine failed")), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "engine failed"):
                native_chat(self.arguments("--serve", "--port", "0"))
        self.assertEqual(servers[0].socket.fileno(), -1)

    def test_busy_shared_queue_keeps_terminal_open_and_preserves_turn(self):
        engine = RecordingEngine()
        replies = [(503, {"error": {"type": "server_busy", "message": "full"}}),
                   (200, {"choices": [{"message": {"content": "answer"}}]})]
        with patch("mana_engine.adapters.qwen.qwen_cli.executor", return_value=engine), \
                patch("mana_engine.serving.server.ChatService.complete", side_effect=replies) as complete, \
                patch("builtins.input", side_effect=["busy", "retry", "/quit"]), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            native_chat(self.arguments())
        self.assertTrue(engine.closed)
        self.assertEqual(complete.call_args_list[1][0][0]["messages"], [{"role": "user", "content": "retry"}])


if __name__ == "__main__":
    unittest.main()
