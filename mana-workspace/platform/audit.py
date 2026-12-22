"""ASGI request/response history. Credential fields and binary payloads are excluded."""

import json
import time
import tempfile
from .identity import request_origin

SENSITIVE = {
    "password",
    "secret",
    "token",
    "authorization",
    "access_token",
    "refresh_token",
    "client_secret",
    "api_key",
}


def preview(data, content_type):
    if not data:
        return None
    if "json" not in content_type:
        return "[binary or non-JSON payload]"

    def clean(value):
        if isinstance(value, dict):
            return {
                k: "[redacted]" if k.lower() in SENSITIVE else clean(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [clean(v) for v in value]
        return value

    try:
        if hasattr(data, "seek"):
            if data.tell() == 0:
                return None
            data.seek(0)
            parsed = json.load(data)
        else:
            parsed = json.loads(data)
        return json.dumps(clean(parsed), ensure_ascii=False)
    except (UnicodeError, ValueError):
        return "[incomplete JSON]"


class Audit:
    def __init__(self, app, store, origin):
        self.app, self.store, self.origin = app, store, origin

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path, method = scope["path"], scope["method"]
        if (
            path == "/"
            or path.startswith("/assets/")
            or path.startswith("/swagger-assets/")
        ):
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        req = tempfile.SpooledTemporaryFile(max_size=2 << 20)
        res = tempfile.SpooledTemporaryFile(max_size=2 << 20)
        start = time.monotonic()
        code = 500
        ctype = ""
        capture = not path.startswith(("/auth/", "/api/admin/logs", "/api/settings/access", "/api/settings/model-connection",
                                       "/api/bot-channels", "/api/personal-context"))
        kb_path = path.startswith("/api/knowledge/")
        if kb_path and path.endswith("/history") and method == "GET":
            capture = False
        save_before_reply = kb_path and path.endswith(("/answer", "/search")) and method == "POST"
        final_body = None

        async def read():
            event = await receive()
            if (
                capture
                and "application/json" in headers.get(b"content-type", b"").decode()
            ):
                req.write(event.get("body", b""))
            return event

        async def write(event):
            nonlocal code, ctype, final_body
            if event["type"] == "http.response.start":
                code = event["status"]
                ctype = (
                    dict(event.get("headers", [])).get(b"content-type", b"").decode()
                )
            if capture and "json" in ctype and event["type"] == "http.response.body":
                res.write(event.get("body", b""))
                if save_before_reply and code == 200 and not event.get("more_body", False):
                    # A client can immediately reopen its history after receiving this response.
                    final_body = event
                    return
            await send(event)

        try:
            origin = headers.get(b"origin", b"").decode()
            if (
                method not in ("GET", "HEAD", "OPTIONS")
                and origin
                and origin != request_origin(scope, self.origin)
                and path != "/auth/saml/callback"
            ):
                await write(
                    {"type": "http.response.start", "status": 403, "headers": []}
                )
                return await write(
                    {
                        "type": "http.response.body",
                        "body": b"Cross-origin operation rejected",
                    }
                )
            await self.app(scope, read, write)
        finally:
            p = scope.get("state", {}).get("principal", {})
            with self.store.db() as db:
                db.execute(
                    "INSERT INTO events(ts,tenant,user,method,path,status,ms,request,response) VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        time.time(),
                        p.get("tenant", ""),
                        p.get("user", ""),
                        method,
                        path,
                        code,
                        (time.monotonic() - start) * 1000,
                        preview(req, headers.get(b"content-type", b"").decode())
                        if capture
                        else None,
                        preview(res, ctype) if capture else None,
                    ),
                )
            req.close()
            res.close()
        if final_body is not None:
            await send(final_body)
