"""Local serial chat service. A bounded queue shares one persistent native executor."""
import hashlib
import errno
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit


from .reasoning import advertised_efforts


class ChatService:
    def __init__(self, engine, max_queued=2, ledger=None):
        if max_queued < 0:
            raise ValueError("max queued requests must be nonnegative")
        self.engine = engine
        self.capacity = threading.BoundedSemaphore(max_queued + 1)
        self.execution = threading.Lock()
        self.ledger_lock = threading.Lock()
        self.ledger = Path(ledger) if ledger else None
        if self.ledger:
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
        self.healthy = True
        self.model = "mana_engine-qwen"

    def reasoning_efforts(self):
        return advertised_efforts(self.engine)

    def clear_prompt_cache(self):
        """Serialize a local chat reset with requests sharing the executor."""
        if not self.capacity.acquire(blocking=False):
            raise ValueError("request queue is full; try /clear again shortly")
        try:
            with self.execution:
                if not self.healthy:
                    raise RuntimeError("native executor is unavailable")
                clear = getattr(self.engine, "clear_prompt_cache", None)
                if clear is not None:
                    try:
                        clear()
                    except BaseException:
                        self.healthy = False
                        raise
        finally:
            self.capacity.release()

    def validate(self, body):
        if not isinstance(body, dict):
            raise ValueError("request must be a JSON object")
        supported = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "stream", "n", "reasoning_effort"}
        unknown = sorted(set(body) - supported)
        if unknown:
            raise ValueError("unsupported request fields: " + ", ".join(unknown))
        if body.get("model", self.model) != self.model:
            raise ValueError("unknown model; query /v1/models")
        if body.get("stream", False) or body.get("temperature", 0) != 0 or body.get("n", 1) != 1:
            raise ValueError("this version supports non-streaming greedy generation with n=1")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        for i, message in enumerate(messages):
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or message["role"] not in ("system", "user", "assistant")
                    or not isinstance(message["content"], str)
                    or (message["role"] == "system" and i != 0)):
                raise ValueError("messages require text content and system/user/assistant roles; system must be first")
        if messages[-1]["role"] != "user":
            raise ValueError("the final message must be from the user")
        if "max_tokens" in body and "max_completion_tokens" in body:
            raise ValueError("specify only one token limit")
        tokens = body.get("max_completion_tokens", body.get("max_tokens", 64))
        if isinstance(tokens, bool) or not isinstance(tokens, int) or not 1 <= tokens <= self.engine.context:
            raise ValueError("token limit must be a positive integer within the context capacity")
        return messages, tokens

    def complete(self, body):
        from .reasoning import effort_options
        messages, tokens = self.validate(body)
        options = effort_options(body.get('reasoning_effort'), self.reasoning_efforts())
        if not self.capacity.acquire(blocking=False):
            return 503, {"error": {"message": "request queue is full", "type": "server_busy"}}
        try:
            queued = time.perf_counter()
            with self.execution:
                queue_ms = (time.perf_counter() - queued) * 1000
                if not self.healthy:
                    return 503, {"error": {"message": "native executor is unavailable", "type": "server_unavailable"}}
                try:
                    result = self.engine.generate(messages, tokens, **options)
                    message = dict(role="assistant", content=result["text"])
                    if options:
                        from .text import ThinkStream
                        stream = ThinkStream(lambda _: None, self.engine.protocol_prefix(messages, **options))
                        parsed = stream.finish(result)
                        message.update(content=parsed["text"], reasoning_content=parsed["reasoning_content"])
                except ValueError:
                    raise
                except BaseException:
                    self.healthy = False
                    raise
                identifier = "chatcmpl-" + uuid.uuid4().hex
                metrics = {key: result.get(key) for key in (
                    "ttft_ms", "decode_tokens_per_second", "request_wall_ms", "request_expert_read_bytes",
                    "backend", "eviction_policy", "retention", "ram_cache_budget_bytes", "gpu_cache_budget_bytes",
                    "mtp", "mtp_stats", "mtp_vram_reserve_bytes", "effective_spec_window_mean",
                    "reused_prompt_tokens", "prefilled_prompt_tokens", "prefix_cache")}
                metrics["queue_ms"] = queue_ms
                if self.ledger:
                    record = dict(id=identifier, created=int(time.time()), metrics=metrics,
                                  output_token_ids_sha256=hashlib.sha256(json.dumps(result["generated_token_ids"]).encode()).hexdigest(),
                                  prompt_tokens=result.get("prompt_tokens",len(result.get("prompt_token_ids",[]))), output_tokens=result["output_tokens"],
                                  engine_sha256=result.get("engine_sha256"))
                    with self.ledger_lock, self.ledger.open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                return 200, dict(id=identifier, object="chat.completion", created=int(time.time()), model=body.get("model", self.model),
                                 choices=[dict(index=0, message=message,
                                               finish_reason="stop" if result.get("output_includes_eos") else "length")],
                                 usage=dict(prompt_tokens=result.get("prompt_tokens",len(result.get("prompt_token_ids",[]))), completion_tokens=result["output_tokens"],
                                            total_tokens=result.get("prompt_tokens",len(result.get("prompt_token_ids",[]))) + result["output_tokens"]),
                                 mana_engine=metrics)
        finally:
            self.capacity.release()


def make_server(service, host="127.0.0.1", port=8000, api_key=None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, code, body):
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.reply_bytes(code, data, "application/json; charset=utf-8")

        def reply_bytes(self, code, data, content_type):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def authorized(self):
            if api_key and self.headers.get("Authorization") != "Bearer " + api_key:
                self.reply(401, {"error": {"message": "invalid API key", "type": "authentication_error"}})
                return False
            return True

        def do_GET(self):
            if urlsplit(self.path).path not in ("/health", "/v1/models"):
                self.reply(404, {"error": {"message": "not found"}})
                return
            if not self.authorized():
                return
            if self.path == "/health":
                self.reply(200 if service.healthy else 503, dict(status="ready" if service.healthy else "unavailable",
                    model=service.model, concurrency=1, generation="greedy", streaming=False,
                    configuration={k: v for k, v in service.engine.provenance.items() if k in (
                        "backend", "engine_sha256", "eviction_policy", "retention", "ram_cache_budget_bytes", "gpu_cache_budget_bytes", "budget_scope",
                        "mtp", "mtp_vram_reserve_bytes", "mtp_budget_enforced")}))
            elif self.path == "/v1/models":
                self.reply(200, dict(object="list", data=[dict(id=service.model, object="model", owned_by="local", mana_engine=dict(reasoning_efforts=advertised_efforts(service.engine)))]))
            else:
                self.reply(404, {"error": {"message": "unknown endpoint", "type": "invalid_request_error"}})

        def do_POST(self):
            if not self.authorized():
                return
            if self.path != "/v1/chat/completions":
                self.reply(404, {"error": {"message": "unknown endpoint", "type": "invalid_request_error"}})
                return
            try:
                if self.headers.get("Transfer-Encoding"):
                    raise ValueError("chunked request bodies are unsupported")
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1024 * 1024:
                    self.reply(413, {"error": {"message": "body size must be 1..1048576 bytes", "type": "invalid_request_error"}})
                    return
                self.connection.settimeout(30)
                raw = self.rfile.read(length)
                if len(raw) != length:
                    raise ValueError("incomplete request body")
                status, result = service.complete(json.loads(raw))
                self.reply(status, result)
            except (ValueError, UnicodeDecodeError) as exc:
                self.reply(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception:
                self.reply(500, {"error": {"message": "generation failed; inspect the engine log", "type": "server_error"}})

        def log_message(self, format, *args):
            pass

    try:
        server = ThreadingHTTPServer((host, port), Handler)
    except OSError as error:
        code = getattr(error, "winerror", None) or error.errno
        if code in (errno.EACCES, 10013):
            reason = "access denied; the port may be reserved by the operating system"
        elif code in (errno.EADDRINUSE, 10048):
            reason = "the address is already in use"
        else:
            reason = str(error)
        raise RuntimeError("cannot listen on %s:%d: %s (error %s). "
                           "Choose an available port with --port, for example --port 18080, "
                           "and use the same port in the client's --url." %
                           (host, port, reason, code)) from error
    server.daemon_threads = False
    return server


def serve(args):
    from mana_engine.adapters.qwen.qwen_cli import executor
    # Reserve the listener before loading weights. The request loop starts only
    # after the engine is ready, and startup failure releases the reserved port.
    service = ChatService(None, args.max_queued, args.ledger)
    service.healthy = False
    server = make_server(service, args.host, args.port, args.api_key)
    engine = None
    try:
        print("Loading Qwen; expert cache RAM %s GiB, GPU %s GiB; native log: %s" %
              ("auto" if args.ram_cache_gib is None else args.ram_cache_gib, "auto" if args.gpu_cache_gib is None else args.gpu_cache_gib, args.engine_log), flush=True)
        engine = executor(args, Path(args.engine_log))
        service.engine = engine
        service.healthy = True
        print("Mana Engine ready: http://%s:%d/v1 (model mana_engine-qwen, serial greedy chat)" % server.server_address, flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if engine is not None:
            engine.close()
