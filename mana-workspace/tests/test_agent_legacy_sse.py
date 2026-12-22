"""Exercise the original two-endpoint MCP transport, including its POST target."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import tempfile
import threading
import unittest

from mana.agent.extensions_config import extensions_config
from mana.agent.mcp import MCPClient


class LegacyTransportTests(unittest.TestCase):
    def test_stdio_supervisor_discovers_and_calls_real_dual_endpoint_server(self):
        replies = queue.Queue()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"event: endpoint\ndata: /send?session=fixture\n\n")
                self.wfile.flush()
                while True:
                    item = replies.get()
                    if item is None:
                        return
                    self.wfile.write(
                        b"event: message\ndata: " + json.dumps(item).encode() + b"\n\n"
                    )
                    self.wfile.flush()

            def do_POST(self):
                if self.path != "/send?session=fixture":
                    return self.send_error(404)
                msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(202)
                self.end_headers()
                if "id" not in msg:
                    return
                result = {
                    "initialize": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "fixture", "version": "1"},
                    },
                    "tools/list": {
                        "tools": [
                            {
                                "name": "ping",
                                "inputSchema": {"type": "object", "properties": {}},
                            }
                        ]
                    },
                    "tools/call": {"content": [{"type": "text", "text": "pong"}]},
                }[msg["method"]]
                replies.put(dict(jsonrpc="2.0", id=msg["id"], result=result))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            options = extensions_config(
                {
                    "mcp_servers": {
                        "demo": {
                            "url": "http://127.0.0.1:"
                            + str(server.server_port)
                            + "/sse",
                            "transport": "sse",
                            "allowed_tools": ["ping"],
                            "read_only_tools": ["ping"],
                        }
                    }
                }
            )
            with tempfile.TemporaryDirectory() as folder:
                client = MCPClient(
                    options["mcp_servers"]["demo"], Path(folder), "demo", None
                )
                try:
                    self.assertEqual(client.list_tools()["tools"][0]["name"], "ping")
                    self.assertEqual(
                        client.call("ping", {})["content"][0]["text"], "pong"
                    )
                finally:
                    client.close()
        finally:
            replies.put(None)
            server.shutdown()
            server.server_close()
            thread.join()
