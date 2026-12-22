"""An administrator's tool change must only reach their worker."""

from contextlib import ExitStack
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_workspace_platform import PLATFORM


@unittest.skipUnless(PLATFORM, "install the platform extra")
class DedicatedWorkers(unittest.TestCase):
    def test_indexes_real_pdf_docx_and_xlsx(self):
        import io

        try:
            from docx import Document
            from openpyxl import Workbook
            from reportlab.pdfgen.canvas import Canvas
        except ImportError:
            self.skipTest("document fixture writers unavailable")
        from mana.layout import project_path
        from mana.platform.knowledge import ingest, retrieve, signature
        from mana.platform.store import Store

        model = project_path(".agent-models/embeddings")
        if not (model / "onnx/model_quantized.onnx").exists():
            self.skipTest("local embedding model unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(tmp)
            profile = dict(provider="local", model=str(model))
            profiles = {"local": profile}
            kb = store.put(
                "org", "kb", dict(profile="local", signature=signature(profile))
            )["id"]
            pdf = io.BytesIO()
            canvas = Canvas(pdf)
            canvas.drawString(40, 760, "Planets orbit stars under gravity.")
            canvas.save()
            word = io.BytesIO()
            doc = Document()
            doc.add_paragraph("Knead bread dough, then bake the loaf.")
            doc.save(word)
            excel = io.BytesIO()
            workbook = Workbook()
            workbook.active["A1"] = "Quarterly revenue budget forecast"
            workbook.save(excel)
            records = [
                ingest(store, "org", kb, filename, buf.getvalue(), profiles)
                for filename, buf in [
                    ("astronomy.pdf", pdf),
                    ("baking.docx", word),
                    ("finance.xlsx", excel),
                ]
            ]
            for query, doc in zip(
                [
                    "How do planets orbit stars?",
                    "How do you bake bread?",
                    "Quarterly budget forecast",
                ],
                records,
            ):
                self.assertEqual(
                    retrieve(store, "org", [kb], query, profiles)[0]["file"],
                    doc["digest"],
                )

    def test_per_tenant_tools_and_worker_credentials(self):
        import httpx
        from fastapi.testclient import TestClient
        from mana.platform.app import build
        from mana.platform.local_worker import personal_worker

        with ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            models = root / "empty-models"
            models.mkdir()
            tokens = {
                "MANA_TEST_WORKER_USER_A": "a" * 32,
                "MANA_TEST_WORKER_USER_B": "b" * 32,
            }
            stack.enter_context(patch.dict(os.environ, tokens))
            targets = {
                name: stack.enter_context(
                    personal_worker(root / name, [str(models)], None, None)
                )
                for name in ("a", "b")
            }
            cfg = dict(
                origin="http://localhost",
                tenants=targets,
                embeddings={},
                accounts={
                    "alice": dict(
                        tenant="a", admin=True, token_env="MANA_TEST_WORKER_USER_A"
                    ),
                    "bob": dict(
                        tenant="b", admin=True, token_env="MANA_TEST_WORKER_USER_B"
                    ),
                },
            )
            c = stack.enter_context(
                TestClient(build(cfg, root / "gateway"), base_url="http://localhost")
            )
            c.headers["Authorization"] = "Bearer " + tokens["MANA_TEST_WORKER_USER_A"]
            self.assertIn("read_file", c.get("/api/admin/tools").json()["tools"])
            r = c.put("/api/admin/tools", json={"disabled": ["read_file"]})
            self.assertEqual(r.status_code, 200, r.text)
            c.headers["Authorization"] = "Bearer " + tokens["MANA_TEST_WORKER_USER_B"]
            self.assertNotIn("read_file", c.get("/api/admin/tools").json()["disabled"])
            wrong = httpx.get(
                targets["a"]["url"] + "/api/agent/tools",
                headers={"Authorization": "Bearer " + targets["b"]["private_key"]},
                trust_env=False,
            )
            self.assertEqual(wrong.status_code, 401)
            c.headers["Authorization"] = "Bearer " + tokens["MANA_TEST_WORKER_USER_A"]
            self.assertIn("read_file", c.get("/api/admin/tools").json()["disabled"])
