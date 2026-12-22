"""Shared terminal conversation for local native inference and the HTTP client."""
import sys
import threading
from pathlib import Path


def show(result):
    content = result["choices"][0]["message"]["content"]
    print(content, flush=True)
    fields = []
    metrics = result.get("mana_engine", {})
    for key, label, divisor in (("queue_ms", "queue s", 1000), ("ttft_ms", "TTFT s", 1000),
                                ("decode_tokens_per_second", "decode tok/s", 1),
                                ("request_expert_read_bytes", "request reads GiB", 2**30)):
        value = metrics.get(key)
        if value is not None:
            fields.append("%s %.2f" % (label, value / divisor))
    mtp = metrics.get("mtp_stats") or {}
    if mtp.get("enabled"):
        fields.append("MTP accepted %d/%d" % (mtp["drafts_accepted"], mtp["drafts_offered"]))
    reused = metrics.get("reused_prompt_tokens", 0) or 0
    if reused:
        fields.append("reused %d prompt tokens" % reused)
    if fields:
        print("[" + " | ".join(fields) + "]", flush=True)
    return content


def session(complete, system=None, prompt=None, stop_on_failure=False, on_clear=None):
    initial = [{"role": "system", "content": system}] if system else []
    if prompt is not None:
        show(complete(initial + [{"role": "user", "content": prompt}]))
        return
    messages = list(initial)
    print("Mana Engine chat ready. /clear resets history; /quit exits.", flush=True)
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text in ("/quit", "/exit"):
            return
        if text == "/clear":
            try:
                if on_clear is not None:
                    on_clear()
            except ValueError as error:
                print(str(error), file=sys.stderr, flush=True)
                continue
            except RuntimeError as error:
                if stop_on_failure:
                    raise
                print(str(error), file=sys.stderr, flush=True)
                continue
            messages = list(initial)
            print("History cleared.", flush=True)
            continue
        if not text:
            continue
        request = messages + [{"role": "user", "content": text}]
        try:
            answer = show(complete(request))
        except ValueError as error:
            # Rejected input does not consume a turn; /clear can recover from
            # a full context without reloading the model.
            print(str(error), file=sys.stderr, flush=True)
            continue
        except RuntimeError as error:
            if stop_on_failure:
                raise
            print(str(error), file=sys.stderr, flush=True)
            continue
        except KeyboardInterrupt:
            print()
            return
        messages = request + [{"role": "assistant", "content": answer}]


def native_chat(args):
    from mana_engine.adapters.qwen.qwen_cli import executor
    from mana_engine.serving.server import ChatService, make_server

    if not 1 <= args.tokens <= args.context:
        raise ValueError("--tokens must be a positive integer within --context")
    engine = server = thread = None
    try:
        service = ChatService(None, max_queued=args.max_queued if args.serve else 0, ledger=args.ledger)
        service.healthy = False
        if args.serve:
            # Bind before loading weights; serve requests only when ready.
            server = make_server(service, args.host, args.port, args.api_key)
        budget = lambda value: "auto" if value is None else "%.2f GiB" % value
        print("Loading Qwen; expert cache RAM %s, GPU %s; native log: %s" %
              (budget(args.ram_cache_gib), budget(args.gpu_cache_gib), args.engine_log), flush=True)
        engine = executor(args, Path(args.engine_log))
        service.engine = engine
        service.healthy = True
        if server is not None:
            thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .2}, daemon=True)
            thread.start()
            host, port = server.server_address
            display_host = "127.0.0.1" if host == "0.0.0.0" else host
            print("Model API: http://%s:%d/v1" % (display_host, port), flush=True)
            if host == "0.0.0.0":
                print("LAN access: use this computer's LAN IP with port %d." % port, flush=True)

        def complete(messages):
            status, result = service.complete(dict(model=service.model, messages=messages,
                                                   max_tokens=args.tokens, temperature=0, stream=False))
            if status != 200:
                if result["error"]["type"] == "server_busy":
                    raise ValueError("request queue is full; try again shortly")
                raise RuntimeError(result["error"]["message"])
            return result

        session(complete, args.system, args.prompt, stop_on_failure=True,
                on_clear=service.clear_prompt_cache)
    except KeyboardInterrupt:
        print()
    finally:
        try:
            if server is not None:
                if thread is not None and thread.is_alive():
                    server.shutdown()
                    thread.join()
                # Wait for accepted HTTP requests before closing their engine.
                server.server_close()
        finally:
            if engine is not None:
                engine.close()
