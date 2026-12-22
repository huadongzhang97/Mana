"""Legacy MCP endpoint discovery and messages on a persistent event stream."""

import json
import time
from urllib.parse import urljoin
from .advanced_config import secure_url
from .extensions_config import origin
from .http_support import open_http
from .oauth import access_token


class LegacySSE:
    def __init__(self, config):
        self.config = config
        self.stream = self.endpoint = None

    def headers(self):
        token = access_token(self.config)
        return {"Authorization": "Bearer " + token} if token else {}

    def event(self, deadline):
        kind, lines, size = "message", [], 0
        while time.monotonic() < deadline:
            line = self.stream.readline(65537)
            if not line:
                raise EOFError("MCP SSE stream closed")
            size += len(line)
            if len(line) > 65536 or size > 2 * 1024 * 1024:
                raise ValueError("MCP SSE event exceeds size limit")
            line = line.decode("utf-8").rstrip("\r\n")
            if not line:
                if lines:
                    return kind, "\n".join(lines)
                kind, size = "message", 0
            elif line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                lines.append(line[5:].lstrip(" "))
        raise TimeoutError("MCP SSE timed out")

    def call(self, message):
        url = self.config["url"]
        timeout = self.config["timeout_seconds"]
        deadline = time.monotonic() + timeout
        if self.stream is None:
            self.stream = open_http(
                url,
                headers=dict(self.headers(), Accept="text/event-stream"),
                timeout=timeout,
            )
            if (
                self.stream.status != 200
                or self.stream.headers.get_content_type() != "text/event-stream"
            ):
                raise ValueError("MCP requires an event stream")
            kind, target = self.event(deadline)
            endpoint = secure_url(urljoin(url, target))
            if kind != "endpoint" or origin(endpoint) != origin(url):
                raise ValueError("MCP requires a same-origin message endpoint")
            self.endpoint = endpoint
        with open_http(
            self.endpoint,
            "POST",
            json.dumps(message).encode(),
            dict(self.headers(), **{"Content-Type": "application/json"}),
            timeout,
        ) as response:
            if not 200 <= response.status < 300:
                raise ValueError(
                    "MCP message rejected with HTTP " + str(response.status)
                )
        if "id" not in message:
            return None
        while True:
            kind, payload = self.event(deadline)
            if kind == "message":
                reply = json.loads(payload)
                if reply.get("id") == message["id"] and (
                    "result" in reply or "error" in reply
                ):
                    return reply

    def close(self):
        if self.stream is not None:
            self.stream.close()
