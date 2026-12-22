"""Coverage of provider payloads, worker authorization and Agent lookups."""

import json
from unittest import TestCase, skipUnless
from unittest.mock import patch
from test_workspace_platform import PLATFORM
import test_workspace_platform
from mana.agent.knowledge_context import with_references


class RetrievalTurns(TestCase):
    def test_real_agent_loop_refreshes_references_on_second_generation(self):
        from pathlib import Path
        import tempfile
        from test_agent_closeout import ScriptedEngine, frame
        from mana.agent.extended_tools import AgentTools
        from mana.agent.runtime import run_task

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            out = root / "trace"
            out.mkdir()
            (root / "note.txt").write_text("new followup term: Saturn")
            config = dict(
                task="read note",
                workspace=path,
                output=str(out),
                max_steps=4,
                max_tokens=128,
                permission_mode="read-only",
            )
            calls = []
            engine = ScriptedEngine(
                "harmony",
                [
                    frame("harmony", "read_file", path="note.txt"),
                    json.dumps(dict(final="done")),
                ],
            )

            def lookup(query):
                calls.append(query)
                return [dict(text="evidence-" + str(len(calls)))]

            engine.knowledge_lookup = lookup
            tools = AgentTools(config, out)
            try:
                result = run_task(engine, config, tools, out)
            finally:
                tools.close()
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(calls), 2)
            self.assertIn("Saturn", calls[1])
            turn = json.loads((out / "turn-002.json").read_text("utf-8"))
            references = [
                m["content"] for m in turn["messages"] if m.get("mana_knowledge")
            ]
            self.assertEqual(len(references), 1)
            self.assertIn("evidence-2", references[0])

    def test_refresh_after_tool_and_child_prompt(self):
        calls = []

        def search(q):
            calls.append(q)
            return [dict(text="evidence-" + str(len(calls)))]

        source = [
            dict(role="system", content="rules"),
            dict(role="user", content="find planets"),
        ]
        first = with_references(source, search)
        after = with_references(
            first
            + [
                dict(role="assistant", content="tool"),
                dict(role="tool", content="Saturn"),
            ],
            search,
        )
        self.assertEqual(calls, ["find planets", "find planets\nSaturn"])
        self.assertEqual(sum(bool(m.get("mana_knowledge")) for m in after), 1)
        self.assertIn("evidence-2", after[1]["content"])
        self.assertEqual(after[-1]["role"], "tool")


@skipUnless(PLATFORM, "install platform extras")
class Providers(TestCase):
    def test_http_profiles_handle_document_and_query(self):
        from mana.platform.knowledge import vectors
        import numpy as np

        for purpose in ("document", "query"):
            for provider in (
                "openai",
                "qwen",
                "azure",
                "jina",
                "compatible",
                "cohere",
                "gemini",
                "huggingface",
            ):
                with self.subTest(provider=provider, purpose=purpose):
                    profile = dict(
                        provider=provider,
                        model="demo",
                        url="https://example.test/embed",
                        key_env="TEST_EMBED_KEY",
                    )
                    raw = [[0, 3], [4, 0]]

                    def respond(url, method, body, headers):
                        self.assertEqual(method, "POST")
                        if provider == "gemini":
                            self.assertEqual(headers, {"x-goog-api-key": "test"})
                            self.assertEqual(
                                body["requests"][1]["taskType"],
                                "RETRIEVAL_" + purpose.upper(),
                            )
                            return {"embeddings": [{"values": v} for v in raw]}
                        if provider == "cohere":
                            self.assertEqual(body["input_type"], "search_" + purpose)
                            return {"embeddings": {"float": raw}}
                        self.assertEqual(body["input"], ["a", "b"])
                        if provider == "azure":
                            self.assertEqual(headers, {"api-key": "test"})
                        return {
                            "data": [
                                {"index": 1, "embedding": raw[1]},
                                {"index": 0, "embedding": raw[0]},
                            ]
                        }

                    with (
                        patch.dict("os.environ", {"TEST_EMBED_KEY": "test"}),
                        patch("mana.platform.knowledge.json_http", side_effect=respond),
                        patch(
                            "mana.platform.knowledge.json_http_array", return_value=raw
                        ) as tei,
                    ):
                        np.testing.assert_allclose(
                            vectors(profile, ["a", "b"], purpose), [[0, 1], [1, 0]]
                        )
                        if provider == "huggingface":
                            self.assertEqual(
                                tei.call_args.args[1]["inputs"], ["a", "b"]
                            )


class GatewayContract(TestCase):
    @skipUnless(PLATFORM, "install platform extras")
    def setUp(self):
        case = test_workspace_platform.WorkspaceTests()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.client = case.client
        self.root = case.root

    def test_worker_key_bound_to_tenant(self):
        path = "/api/worker/retrieve"
        scope = {"app": "a", "query": "private query"}
        self.assertEqual(self.client.post(path, json=scope).status_code, 403)
        self.assertEqual(
            self.client.post(
                path,
                headers={"Authorization": "Bearer worker-a", "X-MANA-Tenant": "b"},
                json=scope,
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                path,
                headers={"Authorization": "Bearer worker-a", "X-MANA-Tenant": "a"},
                json=scope,
            ).json(),
            {"sources": []},
        )

    def test_complete_json_log_and_credential_redaction(self):
        from mana.platform.audit import preview
        import tempfile

        with tempfile.SpooledTemporaryFile(max_size=4096) as f:
            f.write(
                json.dumps(
                    {
                        "messages": ["x" * 2150000],
                        "credentials": {"password": "fixture"},
                    }
                ).encode()
            )
            stored = json.loads(preview(f, "application/json"))
        self.assertEqual(len(stored["messages"][0]), 2150000)
        self.assertEqual(stored["credentials"]["password"], "[redacted]")

    def test_single_scheduler_owner(self):
        from mana.platform.process_lock import exclusive_directory

        with exclusive_directory(self.root):
            with self.assertRaises(RuntimeError):
                with exclusive_directory(self.root):
                    self.fail("a second owner acquired the lock")
        with exclusive_directory(self.root):
            pass
