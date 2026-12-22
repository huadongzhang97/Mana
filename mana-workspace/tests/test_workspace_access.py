"""Exercise both personal access modes against the same workspace directory."""

from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlsplit

from fastapi.testclient import TestClient

from mana.platform.app import build


class PersonalAccessTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {
            "origin": "http://127.0.0.1:18090",
            "personal": True,
            "tenants": {"personal": {"url": "http://127.0.0.1:9999"}},
            "accounts": {"personal": {"tenant": "personal", "admin": True}},
            "embeddings": {},
        }

    def client(self, local_access):
        app = build(self.cfg, self.root, local_access=local_access)
        return TestClient(app, headers={"Host": urlsplit(self.cfg["origin"]).netloc})

    def test_upgrade_and_switch_modes(self):
        key_path = self.root / "access.key"
        with self.client(True) as client:
            self.assertFalse(client.get("/api/me").json()["login_required"])
            self.assertFalse(key_path.exists())
            self.assertFalse((self.root / "session.key").exists())
            self.assertEqual(client.post("/auth/token").status_code, 404)
        with self.client(False) as client:
            self.assertEqual(client.get("/api/me").status_code, 401)
            self.assertEqual(client.get("/api/me", headers={"Authorization": "Bearer wrong"}).status_code, 401)
            key = key_path.read_bytes()
            auth = {"Authorization": "Bearer " + key.decode().strip()}
            self.assertEqual(client.post("/auth/token", headers=auth).status_code, 200)
            self.assertTrue(client.get("/api/me").json()["login_required"])
            client.post("/auth/logout").raise_for_status()
            self.assertEqual(client.get("/api/me").status_code, 401)
        with self.client(True) as client:
            self.assertTrue(client.get("/api/me").json()["admin"])
            self.assertEqual(key_path.read_bytes(), key)
        with self.client(False) as client:
            self.assertEqual(client.get("/api/me", headers=auth).status_code, 200)

    def test_local_origin_and_worker_boundary(self):
        for origin in ("http://127.0.0.1:18090", "http://[::1]:18090"):
            self.cfg["origin"] = origin
            with self.subTest(origin=origin), self.client(True) as client:
                self.assertEqual(client.get("/api/me", headers={"Origin": origin}).status_code, 200)
                self.assertEqual(client.get("/api/me", headers={"Host": "other.invalid"}).status_code, 400)
                self.assertEqual(client.get("/api/me", headers={"Sec-Fetch-Site": "same-site"}).status_code, 403)
                for other in ("null", "http://127.0.0.1:18091"):
                    response = client.post("/api/knowledge", json={"name": "foreign"}, headers={"Origin": other})
                    self.assertEqual(response.status_code, 403)
                self.assertEqual(client.post("/api/worker/retrieve", json={}).status_code, 403)
        self.cfg["origin"] = "https://other.invalid"
        with self.assertRaisesRegex(ValueError, "loopback"):
            self.client(True)
