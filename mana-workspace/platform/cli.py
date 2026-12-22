"""Start the personal or federated workspace service."""

import argparse
import errno
import json
import os
import socket
from pathlib import Path
from contextlib import ExitStack

from mana.platform.app import build


DEFAULT_PORT = 18090
# Browsers refuse HTTP on these service ports even when the OS allows a bind.
# https://fetch.spec.whatwg.org/#port-blocking
_BLOCKED_HTTP_PORTS = frozenset({
    1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77,
    79, 87, 95, 101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119, 123,
    135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526,
    530, 531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989, 990, 993, 995,
    1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665,
    6666, 6667, 6668, 6669, 6679, 6697, 10080,
})


def personal_listener(host, port):
    """Keep the selected loopback socket open until Uvicorn takes it over."""
    family = socket.AF_INET6 if host == "::1" else socket.AF_INET
    if port and port not in _BLOCKED_HTTP_PORTS:
        try:
            return socket.create_server((host, port), family=family)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES, 10048, 10013):
                raise
    with ExitStack() as rejected:
        while True:
            listener = socket.create_server((host, 0), family=family)
            if listener.getsockname()[1] not in _BLOCKED_HTTP_PORTS:
                return listener
            # Keep rejected ports bound until a usable one is reserved.
            rejected.callback(listener.close)


def main(argv=None):
    import uvicorn

    import sys

    inputs = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(prog="mana-workspace" if getattr(sys, "frozen", False) else "mana platform")
    p.add_argument("--config", type=Path, help="Operator-owned deployment JSON")
    p.add_argument("--require-key", action="store_true",
                   help="Require the personal workspace access key from the data directory")
    p.add_argument("--data-dir", type=Path, default=Path.home() / ".mana" / "platform")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT,
                   help="Workspace port (default: %(default)s). Personal mode uses a free port if unavailable.")
    p.add_argument(
        "--worker-url",
        help="Connect to an existing worker; personal mode otherwise starts a private worker",
    )
    p.add_argument(
        "--models-root",
        action="append",
        help="Model search directory for the private worker",
    )
    p.add_argument("--workspace", type=Path, help="Agent working directory")
    p.add_argument("--agent-profile", type=Path, help="Trusted Agent tool profile")
    p.add_argument(
        "--check-runtime",
        action="store_true",
        help="Verify packaged native workers and local embeddings",
    )
    p.add_argument(
        "--parent-stdin",
        action="store_true",
        help="Stop gracefully when the supervising parent closes stdin",
    )
    args = p.parse_args(inputs)
    if args.config and args.require_key:
        p.error("--require-key is for the personal workspace; --config supplies its own authentication")
    if not 0 <= args.port <= 65535:
        p.error("--port must be between 0 and 65535")
    if args.check_runtime:
        from mana_engine.api import native_build
        from mana.layout import project_path
        from .knowledge import vectors

        workers = {
            k: native_build(k)["engine_sha256"]
            for k in ("shared", "qwen", "qwen8", "route4", "route8")
        }
        local = dict(
            provider="local", model=str(project_path(".agent-models/embeddings"))
        )
        print(
            json.dumps(
                dict(
                    native=workers,
                    embedding_dimensions=int(
                        vectors(local, ["workspace"], "query").shape[1]
                    ),
                )
            )
        )
        return
    if args.config:
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
    else:
        from mana.layout import project_path
        from mana.layout import PROJECT_ROOT

        local_embeddings = project_path(".agent-models/embeddings")
        if (
            not (local_embeddings / "onnx/model_quantized.onnx").is_file()
            and (PROJECT_ROOT / ".agent-models/embeddings").exists()
        ):
            local_embeddings = PROJECT_ROOT / ".agent-models/embeddings"
        cfg = dict(
            personal=True,
            accounts={"personal": dict(tenant="personal", admin=True)},
            tenants={
                "personal": dict(
                    url=args.worker_url,
                    key_env="MANA_API_KEY" if os.getenv("MANA_API_KEY") else None,
                )
            },
            embeddings={"local": dict(provider="local", model=str(local_embeddings))},
        )
    if cfg.get("personal") and args.host not in ("localhost", "127.0.0.1", "::1"):
        p.error("personal mode binds to loopback only")
    with ExitStack() as stack:
        listener = None
        port = args.port
        if not args.config:
            from .process_lock import exclusive_directory

            args.data_dir.mkdir(parents=True, exist_ok=True)
            stack.enter_context(exclusive_directory(args.data_dir))
            listener = stack.enter_context(personal_listener(args.host, args.port))
            port = listener.getsockname()[1]
            if args.port and port != args.port:
                print(f"Port {args.port} is unavailable. Using port {port}.", flush=True)
            host = "[::1]" if args.host == "::1" else args.host
            cfg["origin"] = f"http://{host}" if port == 80 else f"http://{host}:{port}"
        if not args.config and not args.worker_url:
            from .local_worker import personal_worker

            cfg["tenants"]["personal"] = stack.enter_context(
                personal_worker(
                    args.data_dir, args.models_root, args.workspace, args.agent_profile
                )
            )
        local_access = not args.config and not args.require_key
        from .sharing import PersonalSharing
        sharing = PersonalSharing(args.data_dir, cfg["origin"]) if listener is not None else None
        app = build(cfg, args.data_dir, directory_lock_held=listener is not None,
                    local_access=local_access, sharing=sharing)

        class WorkspaceServer(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets=sockets)
                if self.started and cfg.get("personal"):
                    print(f"Workspace: {cfg['origin']}", flush=True)
                    if not local_access:
                        print(f"Local login key file: {args.data_dir / 'access.key'}", flush=True)

        server = WorkspaceServer(uvicorn.Config(app, host=args.host, port=port, proxy_headers=False))
        if args.parent_stdin:
            import sys
            from threading import Thread

            def supervise():
                while sys.stdin.buffer.read(1):
                    pass
                server.should_exit = True

            Thread(target=supervise, daemon=True).start()
        server.run(sockets=[listener] if listener is not None else None)


if __name__ == "__main__":
    main()
