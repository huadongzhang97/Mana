"""Opt-in personal workspace listeners and the model-only API."""
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Literal
import secrets
import socket
import tempfile

import httpx
import uvicorn
from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, SecretStr, StrictBool
from starlette.background import BackgroundTask

from mana_engine.api import private_address


class AccessChange(BaseModel):
    lan: StrictBool
    api: StrictBool


class LanKeyChange(BaseModel, extra="forbid"):
    key: SecretStr


def valid_lan_key(key):
    # A browser sends this value in an HTTP Authorization header.
    return (12 <= len(key) <= 128 and key == key.strip() and
            key.isascii() and key.isprintable())


def lan_addresses():
    try:
        rows = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM)
    except socket.gaierror:
        rows = ()
    addresses = {row[4][0] for row in rows}
    # A Linux hostname may resolve only to loopback. A UDP route lookup sends no data.
    primary = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))
            primary = probe.getsockname()[0]
            addresses.add(primary)
        except OSError:
            pass
    return sorted((ip for ip in addresses if private_address(ip)), key=lambda ip: (ip != primary, ip))


class PersonalSharing:
    def __init__(self, root, origin):
        self.file = Path(root) / "sharing.json"
        self.origin = origin
        self.keys = {"lan": "", "api": "", "lan_session_id": ""}
        if self.file.is_file():
            saved = json.loads(self.file.read_text(encoding="utf-8"))
            for name in ("lan", "api"):
                value = saved[name]
                if not isinstance(value, str):
                    raise ValueError("Invalid personal sharing configuration")
                if value and len(value) < 32 and not (name == "lan" and valid_lan_key(value)):
                    raise ValueError("Invalid personal sharing configuration")
                self.keys[name] = value
            if self.keys["lan"]:
                # Preserve sessions from the old two-key format until the next LAN key change.
                self.keys["lan_session_id"] = saved.get("lan_session_id") or hashlib.sha256(self.keys["lan"].encode()).hexdigest()
        self.lock = asyncio.Lock()
        self.server = None
        self.urls = []
        self.app = None

    def save(self, keys):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.file.parent, delete=False) as f:
            pending = Path(f.name)
            try:
                json.dump(keys, f)
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                f.close()
                pending.unlink(missing_ok=True)
                raise
        try:
            os.replace(pending, self.file)
        finally:
            pending.unlink(missing_ok=True)

    def info(self):
        return dict(lan=bool(self.server), api=bool(self.keys["api"]), lan_urls=self.urls,
                    api_urls=[base + "/v1" for base in (self.origin, *self.urls)] if self.keys["api"] else [],
                    lan_key=self.keys["lan"] if self.server else "", api_key=self.keys["api"])

    def lan_session(self):
        return self.keys["lan_session_id"] or None

    async def listen(self):
        from urllib.parse import urlsplit
        port = urlsplit(self.origin).port or 80
        addresses = lan_addresses()
        if not addresses:
            raise ValueError("No private IPv4 network address is available.")
        async def ingress(scope, receive, send):
            if not self.server or not self.keys["lan"] or not private_address(scope["client"][0]):
                return await Response(status_code=403)(scope, receive, send)
            scope = dict(scope, state={**scope.get("state", {}), "mana_lan": True})
            await self.app(scope, receive, send)

        sockets = []
        try:
            for ip in addresses:
                sockets.append(socket.create_server((ip, port)))
            config = uvicorn.Config(ingress, lifespan="off", proxy_headers=False, access_log=False,
                                    log_config=None, timeout_graceful_shutdown=2)
            config.load()
            server = uvicorn.Server(config)
            server.lifespan = config.lifespan_class(config)
            await server.startup(sockets=sockets)
        except BaseException:
            for sock in sockets:
                sock.close()
            raise
        self.server = server
        self.urls = [f"http://{ip}:{port}" if port != 80 else f"http://{ip}" for ip in addresses]

    async def close(self):
        server, self.server = self.server, None
        self.urls = []
        if server:
            # Stop accepting and close existing transports, including streaming clients.
            for listener in server.servers:
                listener.close()
            for conn in list(server.server_state.connections):
                conn.transport.close()
            await server.shutdown()

    async def start(self, app):
        self.app = app
        if self.keys["lan"]:
            try:
                await self.listen()
            except (OSError, ValueError) as exc:
                logging.getLogger(__name__).warning("LAN sharing unavailable at startup: %s", exc)

    async def change(self, lan, api):
        async with self.lock:
            keys = {name: (self.keys[name] or secrets.token_urlsafe(32)) if enabled else ""
                    for name, enabled in (("lan", lan), ("api", api))}
            keys["lan_session_id"] = (self.lan_session() or secrets.token_urlsafe(32)) if lan else ""
            opened = lan and self.server is None
            try:
                if opened:
                    await self.listen()
                self.save(keys)
            except (OSError, ValueError) as exc:
                if opened:
                    await self.close()
                if isinstance(exc, ValueError):
                    raise HTTPException(409, str(exc)) from exc
                logging.getLogger(__name__).warning("Cannot apply access settings: %s", exc)
                raise HTTPException(409, "Could not save settings or bind the LAN port.") from exc
            self.keys = keys
            if not lan:
                await self.close()

    async def replace_key(self, kind, custom=None):
        async with self.lock:
            if not self.keys[kind] or (kind == "lan" and self.server is None):
                raise HTTPException(409, "Enable this access option before changing its key.")
            value = custom if custom is not None else secrets.token_urlsafe(32)
            if custom is not None and not valid_lan_key(value):
                raise HTTPException(400, "Use 12 to 128 printable ASCII characters with no leading or trailing spaces.")
            if value in (self.keys["lan"], self.keys["api"]):
                raise HTTPException(400, "Choose a different key from the current LAN and API keys.")
            updated = {**self.keys, kind: value}
            if kind == "lan":
                updated["lan_session_id"] = secrets.token_urlsafe(32)
            try:
                self.save(updated)
            except OSError as exc:
                raise HTTPException(409, "Could not save the new key.") from exc
            self.keys = updated

    def routes(self, app, admin, connection):
        from fastapi import Depends

        def require_host(request):
            if getattr(request.state, "mana_lan", False):
                raise HTTPException(403, "Change access settings on the host computer.")

        def settings_response():
            return JSONResponse(self.info(), headers={"Cache-Control":"no-store"})

        @app.get("/api/settings/access")
        async def settings(request: Request, p=Depends(admin)):
            require_host(request)
            return settings_response()

        @app.put("/api/settings/access")
        async def update(request: Request, body: AccessChange, p=Depends(admin)):
            require_host(request)
            await self.change(body.lan, body.api)
            return settings_response()

        @app.post("/api/settings/access/{kind}/regenerate")
        async def regenerate(kind: Literal["lan","api"], request: Request, p=Depends(admin)):
            require_host(request)
            await self.replace_key(kind)
            return settings_response()

        @app.put("/api/settings/access/lan/key")
        async def custom_lan_key(request: Request, body: LanKeyChange, p=Depends(admin)):
            require_host(request)
            await self.replace_key("lan", body.key.get_secret_value())
            return settings_response()

        async def inference(request: Request):
            key = self.keys["api"]
            if not key:
                raise HTTPException(404, "The model API is disabled.")
            if not secrets.compare_digest(request.headers.get("authorization", "").encode(),
                                          ("Bearer " + key).encode()):
                raise HTTPException(401, "Invalid model API key", headers={"WWW-Authenticate":"Bearer"})
            principal = dict(user="personal", tenant="personal", admin=False)
            request.state.principal = principal
            url, headers = connection(principal)
            client = httpx.AsyncClient(timeout=httpx.Timeout(1500, connect=5), trust_env=False)
            try:
                payload = await request.body() if request.method == "POST" else None
                if payload is not None:
                    headers["Content-Type"] = "application/json"
                outgoing = client.build_request(request.method, url + request.url.path, headers=headers, content=payload)
                response = await client.send(outgoing, stream=True)
            except httpx.RequestError as exc:
                await client.aclose()
                raise HTTPException(503, "Model worker unavailable") from exc
            except BaseException:
                await client.aclose()
                raise

            async def stream():
                try:
                    async for chunk in response.aiter_bytes():
                        yield chunk
                finally:
                    await response.aclose()
                    await client.aclose()
            return StreamingResponse(stream(), status_code=response.status_code,
                                     media_type=response.headers.get("content-type", "application/json"),
                                     background=BackgroundTask(client.aclose))

        app.get("/v1/models")(inference)
        app.post("/v1/chat/completions")(inference)
