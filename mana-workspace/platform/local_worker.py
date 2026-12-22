"""A private model worker for the single-user workspace launcher."""

from contextlib import contextmanager
from pathlib import Path
import secrets
from threading import Thread


@contextmanager
def personal_worker(root, model_roots, workspace, profile):
    from mana.serving.service import Conversations, ModelManager, make_worker_server
    from mana.agent.service import AgentService
    from mana.layout import PROJECT_ROOT

    root = Path(root)
    workspace = Path(workspace or root / "workspace")
    workspace.mkdir(parents=True, exist_ok=True)
    manager = ModelManager(root / "studio" / "workers", model_roots)
    key = secrets.token_urlsafe(36)
    server = make_worker_server(
        manager, Conversations(root / "studio" / "chats.db"), port=0, api_key=key
    )
    thread = None
    try:
        server.agent_service = AgentService(
            manager, root / "studio" / "agents", [workspace],
            profile if profile is not None else PROJECT_ROOT / "configs/agents/personal.json"
        )
        thread = Thread(
            target=server.serve_forever, name="personal-model-worker", daemon=True
        )
        thread.start()
        yield dict(
            url="http://127.0.0.1:" + str(server.server_port),
            private_key=key,
                local_model_folders=True,
            service=server.agent_service,
        )
    finally:
        if thread:
            server.shutdown()
            thread.join()
        if getattr(server, "agent_service", None):
            server.agent_service.close()
        manager.stop()
        server.server_close()
