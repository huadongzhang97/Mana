"""Exercise sharing through real sockets and a private model worker."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import unittest

import httpx

from mana.platform.sharing import lan_addresses


class Worker(BaseHTTPRequestHandler):
    def send_body(self, content, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(content.encode())

    def do_GET(self):
        if self.path == "/v1/models":
            self.send_body('{"object":"list","data":[{"id":"fixture"}]}')
        else:
            self.send_body('{"data":[],"state":"idle"}')

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/chat/completions":
            self.send_error(404)
        elif body.get("stream"):
            self.send_body('data: {"choices":[{"delta":{"content":"4"}}]}\n\ndata: [DONE]\n\n', "text/event-stream")
        else:
            self.send_body('{"choices":[{"message":{"role":"assistant","content":"4"}}]}')

    def log_message(self, *args):
        pass


@contextmanager
def workspace(root, key=False, worker_type=Worker):
    worker = ThreadingHTTPServer(("127.0.0.1",0), worker_type)
    thread = threading.Thread(target=worker.serve_forever, daemon=True)
    thread.start()
    cmd = [os.environ["MANA_SHARING_TEST_BINARY"]] if os.getenv("MANA_SHARING_TEST_BINARY") else [sys.executable,"-B","-m","mana.platform.cli"]
    logfile = root / "launcher.log"
    try:
        with logfile.open("wb") as log:
            proc = subprocess.Popen(cmd + ["--port","0","--parent-stdin","--data-dir",str(root),
                "--worker-url", f"http://127.0.0.1:{worker.server_port}"] + (["--require-key"] if key else []),
                stdin=subprocess.PIPE, stdout=log, stderr=log)
            try:
                for _ in range(600):
                    addr = re.search(r"^Workspace: (http://[^\s]+)", logfile.read_text("utf8",errors="replace"), re.M)
                    if addr:
                        break
                    if proc.poll() is not None:
                        raise RuntimeError(logfile.read_text(errors="replace")[-1200:])
                    time.sleep(.15)
                else:
                    raise TimeoutError("Personal workspace startup")
                with httpx.Client(base_url=addr[1],trust_env=False,timeout=15) as c:
                    if key:
                        c.headers["Authorization"] = "Bearer " + (root/"access.key").read_text().strip()
                    yield c
            finally:
                proc.stdin.close()
                proc.wait(90)
    finally:
        worker.shutdown()
        worker.server_close()
        thread.join()


class SharingPersistenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_legacy_session_and_failed_save(self):
        from hashlib import sha256
        from unittest.mock import patch
        from fastapi import HTTPException
        from mana.platform.sharing import PersonalSharing

        with tempfile.TemporaryDirectory() as tmp:
            saved = {name:secrets.token_urlsafe(32) for name in ("lan","api")}
            file = Path(tmp)/"sharing.json"
            file.write_text(json.dumps(saved), encoding="utf-8")
            settings = PersonalSharing(tmp, "http://127.0.0.1")
            self.assertEqual(settings.lan_session(), sha256(saved["lan"].encode()).hexdigest())
            previous = settings.keys.copy()
            with patch.object(settings,"save",side_effect=OSError("read-only")), self.assertRaises(HTTPException):
                await settings.replace_key("api")
            self.assertEqual(settings.keys,previous)
            self.assertEqual(json.loads(file.read_text(encoding="utf-8")),saved)
            await settings.replace_key("api")
            restored = PersonalSharing(tmp,"http://127.0.0.1")
            self.assertEqual(restored.keys, settings.keys)
            self.assertEqual(restored.lan_session(),previous["lan_session_id"])
            self.assertNotEqual(restored.keys["api"],saved["api"])

class SharingTests(unittest.TestCase):
    def test_model_api_toggle_stream_revocation_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with workspace(root) as c:
                self.assertTrue(c.get("/api/me").json()["can_manage_access"])
                settings = "/api/settings/access"
                self.assertFalse(c.get(settings).json()["api"])
                self.assertEqual(c.get("/v1/models").status_code,404)
                state = c.put(settings,json={"lan":False,"api":True}).json()
                self.assertEqual(state["api_urls"],[str(c.base_url).rstrip("/") + "/v1"])
                headers = {"Authorization":"Bearer " + state["api_key"]}
                self.assertEqual(c.get("/v1/models").status_code,401)
                self.assertEqual(c.get("/v1/models",headers=headers).json()["data"][0]["id"],"fixture")
                body = {"model":"fixture","messages":[{"role":"user","content":"2+2?"}]}
                self.assertEqual(c.post("/v1/chat/completions",headers=headers,json=body).json()["choices"][0]["message"]["content"],"4")
                self.assertIn("data: [DONE]", c.post("/v1/chat/completions",headers=headers,json={**body,"stream":True}).text)
            with workspace(root, key=True) as c:
                self.assertEqual(c.get(settings).json()["api_key"],state["api_key"])
                self.assertEqual(c.get("/api/me",headers=headers).status_code,401)
                self.assertTrue(c.put(settings,json={"lan":False,"api":False}).is_success)
                self.assertEqual(c.get("/v1/models",headers=headers).status_code,404)
                later = c.put(settings,json={"lan":False,"api":True}).json()
                self.assertNotEqual(later["api_key"],state["api_key"])
                self.assertEqual(c.get("/v1/models",headers=headers).status_code,401)

    def test_api_key_rotation_without_lan(self):
        route = "/api/settings/access"
        rotate = route + "/api/regenerate"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with workspace(root) as c:
                self.assertEqual(c.post(rotate).status_code, 409)
                state = c.put(route,json={"lan":False,"api":True}).json()
                response = c.post(rotate)
                self.assertEqual(response.status_code,200)
                self.assertEqual(response.headers["cache-control"],"no-store")
                new = response.json()
                self.assertFalse(new["lan"])
                self.assertNotEqual(state["api_key"],new["api_key"])
                for token,expected in ((state["api_key"],401),(new["api_key"],200)):
                    self.assertEqual(c.get("/v1/models",headers={"Authorization":"Bearer "+token}).status_code,expected)
                self.assertEqual(c.put(route+"/api/key",json={"key":"unused"}).status_code,404)
            with workspace(root) as c:
                self.assertEqual(c.get(route).json()["api_key"],new["api_key"])

    @unittest.skipUnless(lan_addresses(), "requires an active private IPv4 interface")
    def test_lan_rotation_revokes_sessions_even_when_a_custom_key_is_reused(self):
        path = "/api/settings/access"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with workspace(root) as host:
                both = host.put(path,json={"lan":True,"api":True}).json()
                custom = "Personal-" + secrets.token_hex(4)
                with httpx.Client(base_url=both["lan_urls"][0],trust_env=False,timeout=8) as peer:
                    def login(key):
                        return peer.post("/auth/token",headers={"Authorization":"Bearer "+key})
                    self.assertEqual(login(both["lan_key"]).status_code,200)
                    self.assertEqual(peer.post(path+"/lan/regenerate").status_code,403)
                    self.assertEqual(peer.post(path+"/api/regenerate").status_code,403)
                    self.assertEqual(peer.put(path+"/lan/key",json={"key":custom}).status_code,403)
                    self.assertEqual(host.put(path+"/lan/key",json={"key":"short"}).status_code,400)
                    self.assertEqual(host.put(path+"/lan/key",json={"key":both["api_key"]}).status_code,400)
                    self.assertEqual(peer.get("/api/me").status_code,200)
                    issued = host.put(path+"/lan/key",json={"key":custom})
                    self.assertEqual(issued.status_code,200)
                    self.assertEqual(issued.json()["api_key"],both["api_key"])
                    self.assertEqual(peer.get("/api/me").status_code,401)
                    self.assertEqual(login(both["lan_key"]).status_code,401)
                    self.assertEqual(login(custom).status_code,200)
                    cookie = peer.cookies.get("mana_platform")
                    host.post(path+"/api/regenerate").raise_for_status()
                    self.assertEqual(peer.get("/api/me").status_code,200)
                    rotated = host.post(path+"/lan/regenerate").json()
                    self.assertNotEqual(rotated["lan_key"],custom)
                    self.assertEqual(login(custom).status_code,401)
                    self.assertEqual(login(rotated["lan_key"]).status_code,200)
                    host.put(path+"/lan/key",json={"key":custom}).raise_for_status()
                    self.assertEqual(peer.get("/api/me",headers={"Cookie":"mana_platform="+cookie}).status_code,401)
                    self.assertEqual(login(custom).status_code,200)
            with workspace(root) as host:
                state=host.get(path).json()
                self.assertEqual(state["lan_key"],custom)
                self.assertEqual(state["api_key"],rotated["api_key"])

    @unittest.skipUnless(lan_addresses(), "requires an active private IPv4 interface")
    def test_lan_browser_auth_and_api_are_independent(self):
        with tempfile.TemporaryDirectory() as tmp:
            with workspace(Path(tmp)) as c:
                path = "/api/settings/access"
                state = c.put(path,json={"lan":True,"api":False})
                self.assertEqual(state.status_code,200,state.text)
                state = state.json()
                url = state["lan_urls"][0]
                with httpx.Client(base_url=url,trust_env=False,timeout=8) as peer:
                    self.assertEqual(peer.get("/").status_code,200)
                    self.assertEqual(peer.get("/api/me").status_code,401)
                    self.assertEqual(peer.get("/api/me", headers={"Host":c.base_url.netloc.decode()}).status_code,400)
                    self.assertEqual(peer.post("/auth/token",headers={"Origin":"http://untrusted.invalid"}).status_code,403)
                    login = peer.post("/auth/token",headers={"Origin":url,"Authorization":"Bearer " + state["lan_key"]})
                    self.assertEqual(login.status_code,200,login.text)
                    info = peer.get("/api/me").json()
                    self.assertTrue(info["login_required"])
                    self.assertFalse(info["can_manage_access"])
                    self.assertEqual(peer.get(path).status_code,403)
                    self.assertEqual(peer.put(path,json={"lan":False,"api":False}).status_code,403)
                    self.assertEqual(peer.get("/v1/models").status_code,404)
                    both = c.put(path,json={"lan":True,"api":True}).json()
                    self.assertIn(url + "/v1",both["api_urls"])
                    self.assertEqual(peer.get("/v1/models").status_code,401)
                    token = {"Authorization":"Bearer " + both["api_key"]}
                    self.assertEqual(peer.get("/v1/models",headers=token).status_code,200)
                    self.assertEqual(peer.get("/api/me",headers=token).status_code,401)
                    self.assertTrue(c.put(path,json={"lan":False,"api":True}).is_success)
                    with self.assertRaises(httpx.RequestError):
                        peer.get("/")
                    reenabled = c.put(path,json={"lan":True,"api":False}).json()
                    self.assertNotEqual(reenabled["lan_key"],state["lan_key"])
                    self.assertEqual(peer.get("/api/me").status_code,401)
                    self.assertTrue(c.put(path,json={"lan":False,"api":False}).is_success)
