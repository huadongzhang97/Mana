"""Workspace integration through HTTP, including two principals and a mock inference worker."""

import io
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from uuid import uuid4
from unittest.mock import patch
from zipfile import ZipFile

try:
    from fastapi.testclient import TestClient
    from mana.platform.app import build

    PLATFORM = True
except ImportError:
    PLATFORM = False

from mana.platform.flows import execute


@unittest.skipUnless(PLATFORM, "install the platform extra")
class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {
            "origin": "http://localhost",
            "accounts": {
                "one": {"tenant": "a", "token_env": "MANA_TEST_KEY_A", "admin": True},
                "two": {"tenant": "b", "token_env": "MANA_TEST_KEY_B"},
            },
            "tenants": {
                "a": {"url": "http://localhost:61711", "private_key":"worker-a"},
                "b": {"url": "http://localhost:61712", "private_key":"worker-b"},
            },
            "embeddings": {
                "test": {
                    "provider": "openai",
                    "model": "fixture",
                    "url": "http://localhost:61001/embeddings",
                }
            },
            "prices": {"mana/test-model": [1, 2]},
        }
        env = patch.dict(
            os.environ, {"MANA_TEST_KEY_A": "a" * 32, "MANA_TEST_KEY_B": "b" * 32}
        )
        env.start()
        self.addCleanup(env.stop)
        self.client = TestClient(
            build(self.cfg, self.root), base_url="http://localhost"
        )
        self.addCleanup(self.client.close)
        self.client.headers["Authorization"] = "Bearer " + "a" * 32

    def test_shell_grant_is_forwarded_with_effective_workspace_permission(self):
        import httpx
        sent=[]
        def worker(method,url,**kwargs):
            body=kwargs.get("json") or {}
            if method=="POST":
                sent.append(body)
            return httpx.Response(200,json=dict(id="fixture",status="running",attempts=["one"]))
        with patch("mana.platform.app.httpx.request",side_effect=worker):
            for options,expected in [({},("ask",True)),({"permission":"workspace","allow_exec":True},("workspace",True)),
                                     ({"permission":"read-only"},("read-only",False)),({"allow_exec":False},("ask",False))]:
                response=self.client.post("/api/agents",json=dict(task="test",**options))
                self.assertEqual(response.status_code,202,response.text)
                self.assertEqual((sent[-1]["permission"],sent[-1]["allow_exec"]),expected)
            self.client.post("/api/agents/fixture/continue",json={}).raise_for_status()
            self.assertFalse(sent[-1]["allow_exec"])
            self.assertEqual(self.client.post("/api/agents",json=dict(task="test",permission="read-only",allow_exec=True)).status_code,403)
            user={"Authorization":"Bearer "+"b"*32}
            self.client.post("/api/agents",json=dict(task="test"),headers=user).raise_for_status()
            self.assertFalse(sent[-1]["allow_exec"])
            self.assertEqual(self.client.post("/api/agents",json=dict(task="test",allow_exec=True),headers=user).status_code,403)

    def test_external_efforts_obey_model_and_tenant(self):
        import httpx

        self.cfg["tenants"]["a"]["chat_models"] = {"custom": {
            "provider":"example", "model":"remote", "url":"http://localhost:61713/v1/chat/completions",
            "reasoning_efforts":["low", "high"]}}
        with patch("mana.platform.app.httpx.request", return_value=httpx.Response(200, json={"data":[]})):
            self.assertEqual(self.client.get("/api/models").json()["external_efforts"], {"custom":["low", "high"]})
            other = self.client.get("/api/models", headers={"Authorization":"Bearer " + "b" * 32})
            self.assertEqual(other.json()["external_efforts"], {})
        body = {"model":"custom", "messages":[{"role":"user","content":"2+2?"}]}
        reply = {"model":"remote", "choices":[{"message":{"content":"4"}}],
                 "usage":{"prompt_tokens":5, "completion_tokens":1}}
        with patch("mana.agent.http_support.json_http", return_value=reply) as provider:
            def complete(**options):
                return self.client.post("/v1/chat/completions", json=dict(body, **options))
            self.assertEqual(complete(reasoning_effort="max").status_code, 400)
            provider.assert_not_called()
            self.assertEqual(complete(reasoning_effort="high").status_code, 200)
            self.assertEqual(provider.call_args.args[2]["reasoning_effort"], "high")
            self.assertEqual(complete().status_code, 200)
            self.assertNotIn("reasoning_effort", provider.call_args.args[2])

    def test_context_selection_is_per_model_and_checks_backend_and_weight_limits(self):
        import httpx
        entries=[dict(id="large",context_limit=1048576),dict(id="small",context_limit=4096),
                 dict(id="constrained",context_limit=131072,capabilities=dict(backend="deepseek-native"))]
        def worker(method,url,**options):
            if method=="GET":return httpx.Response(200,json={"data":entries})
            return httpx.Response(200,json=options["json"])
        with patch("mana.platform.app.httpx.request",side_effect=worker):
            path="/api/settings/model-context/"
            self.assertEqual(self.client.put(path+"large",json={"tokens":1048577}).status_code,422)
            self.assertEqual(self.client.put(path+"constrained",json={"tokens":16384}).status_code,422)
            self.assertEqual(self.client.put(path+"large",json={"tokens":32768}).status_code,200)
            rows=self.client.get("/api/models").json()["data"]
            self.assertEqual([m['preferred_context'] for m in rows],[32768,4096,8192])
            self.assertEqual(self.client.post("/api/models/load",json={"id":"large"}).json()["settings"]["context"],32768)
            self.assertEqual(self.client.post("/api/models/load",json={"id":"large","settings":{"context":16384}}).json()["settings"]["context"],16384)
            self.assertEqual(self.client.put(path+"large",json={"automatic":True,"tokens":4096,"minimum":8192}).status_code,422)
            self.assertEqual(self.client.put(path+"large",json={"automatic":True,"tokens":1048576,"minimum":4096}).status_code,200)
            auto=self.client.post("/api/models/load",json={"id":"large"}).json()
            self.assertEqual(auto["settings"]["context"],4096)
            self.assertEqual(auto["context_growth"],{"minimum":4096,"maximum":1048576})
            self.assertNotIn("context_growth",self.client.post("/api/models/load",json={"id":"large","settings":{"context":16384}}).json())

    def test_speculative_preference_is_per_model_and_applies_on_load(self):
        import httpx
        entries=[dict(id="qwen",speculative=True),dict(id="qwen-no-draft",speculative=False)]
        def worker(method,url,**options):
            if method=="GET":return httpx.Response(200,json={"data":entries})
            return httpx.Response(200,json=options["json"])
        with patch("mana.platform.app.httpx.request",side_effect=worker):
            preferences="/api/settings/model-context/"
            desired={"tokens":8192,"speculative":True}
            self.assertEqual(self.client.put(preferences+"qwen-no-draft",json=desired).status_code,422)
            self.assertEqual(self.client.put(preferences+"qwen",json=dict(desired,speculative=1)).status_code,422)
            self.assertEqual(self.client.put(preferences+"qwen",json=desired).status_code,200)
            self.assertEqual(self.client.put(preferences+"qwen",json={"tokens":4096}).json()["speculative"],True)
            rows=self.client.get("/api/models").json()["data"]
            self.assertTrue(rows[0]["preferred_speculative"])
            self.assertNotIn("preferred_speculative",rows[1])
            def load(**settings):
                return self.client.post("/api/models/load",json={"id":"qwen","settings":settings}).json()["settings"]
            self.assertEqual(load(),{"context":4096,"speculative":True})
            self.assertEqual(load(context=1024),{"context":1024,"speculative":True})
            self.assertEqual(load(speculative=False),{"context":4096,"speculative":False})
            self.assertEqual(load(gpu_mode="layer"),{"context":4096,"gpu_mode":"layer"})

    def test_memory_limits_apply_to_local_loads_and_survive_restart(self):
        import httpx

        path = "/api/settings/memory-limits"
        hardware = {"memory": {"total_bytes": 16 * 2**30}, "gpu": {"total_bytes": 8 * 2**30}}
        probe = patch("mana.platform.app.httpx.request", return_value=httpx.Response(200, json=hardware))
        worker_probe = probe.start()
        self.addCleanup(probe.stop)
        self.assertEqual(self.client.get("/api/system").json(), hardware)
        auto = {"ram_gib": None, "gpu_gib": None}
        self.assertEqual(self.client.get(path).json(), auto)
        limits = {"ram_gib": 8, "gpu_gib": 4.5}
        self.assertEqual(self.client.put(path, json=limits).json(), limits)
        for key in limits:
            self.assertEqual(self.client.put(path, json=dict(limits, **{key: 17})).status_code, 422)
        worker_probe.return_value = httpx.Response(200, json={"memory": hardware["memory"], "gpu": None})
        self.assertEqual(self.client.put(path, json=dict(limits, gpu_gib=1)).status_code, 422)
        self.assertEqual(self.client.put(path, json=dict(limits, ram_gib=7)).status_code, 200)
        self.assertEqual(self.client.put(path, json=limits).status_code, 200)
        worker_probe.return_value = httpx.Response(200, json=hardware)
        with patch("mana.platform.app.httpx.request", return_value=httpx.Response(200, json={})) as worker:
            def load(settings):
                return self.client.post("/api/models/load", json={"id": "local", "settings": settings})

            self.assertEqual(load({}).status_code, 200)
            self.assertEqual(worker.call_args.kwargs["json"]["settings"], limits)
            self.assertEqual(load({"gpu_gib": None, "ram_gib": 3, "context": 2048}).status_code, 200)
            self.assertEqual(worker.call_args.kwargs["json"]["settings"],
                             {"gpu_gib": 4.5, "ram_gib": 3, "context": 2048})
            worker.reset_mock()
            for key in limits:
                self.assertEqual(load({key: 12}).status_code, 422)
            worker.assert_not_called()
            for invalid in (0, -1, True, "8", 2**34):
                self.assertEqual(self.client.put(path, json=dict(limits, ram_gib=invalid)).status_code, 422)
            self.assertEqual(self.client.get(path).json(), limits)
            partial = dict(limits, gpu_gib=None)
            self.assertEqual(self.client.put(path, json=partial).json(), partial)
            self.assertEqual(load({}).status_code, 200)
            self.assertEqual(worker.call_args.kwargs["json"]["settings"], {"ram_gib": 8})
            self.assertEqual(self.client.put(path, json=auto).json(), auto)
            self.assertEqual(load({}).status_code, 200)
            self.assertEqual(worker.call_args.kwargs["json"]["settings"], {})
        self.client.put(path, json=limits).raise_for_status()
        member = {"Authorization": "Bearer " + "b" * 32}
        self.assertEqual(self.client.get(path, headers=member).status_code, 403)
        self.assertEqual(self.client.put(path, json=auto, headers=member).status_code, 403)
        self.cfg["accounts"]["two"]["admin"] = True
        with TestClient(build(self.cfg, self.root), base_url="http://localhost") as restarted:
            self.assertEqual(restarted.get(path, headers=member).json(), auto)
            self.assertEqual(restarted.get(path, headers=self.client.headers).json(), limits)

    def test_send_mode_is_private_and_survives_restart(self):
        path = "/api/settings/message-delivery"
        self.assertEqual(self.client.get("/api/me").json()["message_delivery"], "queue")
        self.client.put(path, json={"mode": "steer"}).raise_for_status()
        member = {"Authorization": "Bearer " + "b" * 32}
        self.assertEqual(self.client.get("/api/me", headers=member).json()["message_delivery"], "queue")
        self.assertEqual(self.client.put(path, json={"mode": "unknown"}).status_code, 422)
        with TestClient(build(self.cfg, self.root), base_url="http://localhost") as restarted:
            self.assertEqual(restarted.get("/api/me", headers=self.client.headers).json()["message_delivery"], "steer")

    def test_guidance_targets_one_external_turn_and_is_idempotent(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        entered, release = Event(), Event()
        calls = []
        self.cfg["tenants"]["a"]["chat_models"] = {"remote": {
            "url": "http://localhost:61713/completions", "model": "test", "provider": "fixture"}}
        async def provider(connection, body, **options):
            import asyncio
            calls.append(body["messages"][-1]["content"])
            entered.set()
            if not await asyncio.to_thread(release.wait,10):
                raise AssertionError("external chat gate timed out")
            return {"model": "test", "choices": [{"message": {"role": "assistant", "content": calls[-1]}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        path = "/api/chats/" + str(uuid4())
        turn = {"id": str(uuid4()), "content": "Original", "model": "remote", "conversation": "test"}
        steer = path + "/turns/" + turn["id"] + "/steer"
        correction = {"id": str(uuid4()), "text": "Change the format"}
        with patch("mana.platform.external_model.async_complete", side_effect=provider), ThreadPoolExecutor(1) as pool:
            stream = pool.submit(self.client.post, path + "/turns", json=turn, headers={"Accept": "text/event-stream"})
            try:
                self.assertTrue(entered.wait(8))
                stop = path + "/turns/" + turn["id"] + "/stop"
                member = {"Authorization":"Bearer "+"b"*32}
                self.assertFalse(self.client.post(stop,headers=member).json()["accepted"])
                self.assertFalse(self.client.post(path+"/turns/"+str(uuid4())+"/stop").json()["accepted"])
                self.assertEqual(self.client.post(steer, json=correction, headers={"Authorization":"Bearer "+"b"*32}).status_code, 409)
                self.client.post(steer, json=correction).raise_for_status()
                self.client.post(steer, json=correction).raise_for_status()
                self.assertEqual(self.client.post(steer, json=dict(correction,text="different")).status_code, 409)
            finally:
                release.set()
            reply = stream.result(timeout=10)
            self.assertIn('"reset": true', reply.text)
        record = self.client.get(path).json()["turns"]
        self.assertEqual(calls, ["Original", "Original\n\nChange the format"])
        self.assertEqual(len(record), 1)
        self.assertEqual(record[0]["answer"]["content"], calls[1])
        self.assertEqual(self.client.post(steer, json=correction).status_code, 409)
        self.assertFalse(self.client.post(stop).json()["accepted"])

    def test_chat_turns_are_private_ordered_and_retryable(self):
        import httpx
        route = "/api/chats/" + str(uuid4())
        turn = dict(id=str(uuid4()), content="First question", conversation="demo", model="test-model")
        answer = dict(model="test-model", usage=dict(prompt_tokens=2, completion_tokens=1),
                      choices=[dict(message=dict(role="assistant", content="First answer"))])
        with patch("mana.platform.app.httpx.request", return_value=httpx.Response(200, json=answer)) as worker:
            post = lambda value: self.client.post(route + "/turns", json=value)
            first = post(turn)
            self.assertEqual(first.status_code, 200, first.text)
            self.assertEqual(post(turn).json(), first.json())
            self.assertEqual(worker.call_count, 1)
            follow = dict(turn, id=str(uuid4()), content="Follow up")
            self.assertEqual(post(follow).status_code, 409)
            follow["parent"] = turn["id"]
            self.assertEqual(len(post(follow).json()["turns"]), 2)
            self.assertEqual([m["content"] for m in worker.call_args.kwargs["json"]["messages"]],
                             ["First question", "First answer", "Follow up"])
        self.assertEqual(self.client.get("/api/chats").json()[0]["title"], "First question")
        self.client.headers["Authorization"] = "Bearer " + "b" * 32
        self.assertEqual(self.client.get("/api/chats").json(), [])
        self.assertEqual(self.client.get(route).status_code, 404)
        self.client.delete(route).raise_for_status()
        self.client.headers["Authorization"] = "Bearer " + "a" * 32
        self.assertEqual(len(self.client.get(route).json()["turns"]), 2)
        self.client.delete(route).raise_for_status()
        self.assertEqual(self.client.get("/api/chats").json(), [])

    def test_federated_accounts_cannot_browse_worker_filesystem(self):
        for key in ("a", "b"):
            self.client.headers["Authorization"] = "Bearer " + key * 32
            with patch("mana.platform.app.httpx.request") as upstream:
                self.assertEqual(self.client.get("/api/model-folders").status_code, 403)
                self.assertEqual(self.client.get("/api/library/dependencies").status_code, 403)
                self.assertEqual(self.client.post("/api/library/dependencies",json={"id":"a"}).status_code,403)
                self.assertEqual(self.client.post("/api/model-folders/browse", json={}).status_code, 403)
                self.assertEqual(self.client.post("/api/model-folders", json={"roots": []}).status_code, 403)
                upstream.assert_not_called()

    def test_starter_guide_and_flow_are_localized_persistent_and_retryable(self):
        from mana.platform import knowledge
        with patch.object(knowledge, "vectors", side_effect=AssertionError("unexpected embedding request")):
            book = self.client.get("/api/knowledge?language=zh-CN").json()[0]
            flow = self.client.get("/api/workflows?language=zh-CN").json()[0]
            self.assertEqual(self.client.get("/api/knowledge?language=zh-CN").json(), [book])
            self.assertNotEqual(self.client.get("/api/knowledge").json()[0]["id"], book["id"])
            self.assertEqual(flow["nodes"][1]["kb"], book["id"])
            self.assertEqual(self.client.get("/api/schedules").json(), [])
            self.assertEqual(self.client.get("/api/runs").json(), [])
        base = "/api/knowledge/" + book["id"]
        docs = self.client.get(base + "/documents").json()
        self.assertEqual(len(docs), 3)
        with patch.object(knowledge, "vectors", side_effect=ValueError("encoder unavailable")):
            self.assertEqual(self.client.post(base + "/search", json={"query": "RAM"}).status_code, 400)
        with patch("mana.platform.knowledge.json_http", side_effect=lambda _, method, data, headers:
                   {"data": [{"index": i, "embedding": [1, 0]} for i in range(len(data["input"]))]}) as encoder:
            hits = self.client.post(base + "/search", json={"query": "RAM"}).json()
            self.assertEqual({hit["name"] for hit in hits}, {doc["name"] for doc in docs})
            self.assertEqual(encoder.call_count, 2)
            self.client.post(base + "/search", json={"query": "RAM"}).raise_for_status()
            self.assertEqual(encoder.call_count, 3)
        self.client.delete(base + "/documents/" + docs[0]["id"]).raise_for_status()
        self.client.get("/api/workflows?language=zh-CN").raise_for_status()
        self.assertEqual(len(self.client.get(base + "/documents").json()), 2)

    def test_grounded_examples_require_the_loaded_worker(self):
        import httpx

        book = self.client.get("/api/knowledge").json()[0]
        flow = self.client.get("/api/workflows").json()[0]
        ask = "/api/knowledge/" + book["id"] + "/answer"
        run = "/api/workflows/" + flow["id"] + "/run"
        question = {"query": "Where do I set my limits?"}
        self.assertEqual(flow["nodes"][-1]["after"], ["question", "passages"])
        for state in ("idle", "loading", "error"):
            with patch("mana.platform.app.httpx.request", return_value=httpx.Response(200, json={"state":state})):
                self.assertEqual(self.client.post(ask, json=question).status_code, 409)
                self.assertEqual(self.client.post(run).status_code, 409)
        self.assertFalse(self.client.get("/api/runs").json())

        self.cfg["tenants"]["a"]["chat_models"] = {"test-model":{"provider":"elsewhere"}}
        hits = [dict(name="handbook.txt", text="A new entry", score=1)]
        worker_reply = dict(model="test-model", choices=[{"message":{"content":"Generated text"}}],
                            usage={"prompt_tokens":12, "completion_tokens":2})
        ready = httpx.Response(200, json={"state":"ready", "model":{"id":"test-model"}})
        with patch("mana.platform.knowledge.retrieve", return_value=hits) as retrieve, patch(
            "mana.platform.app.httpx.request", side_effect=[ready, httpx.Response(200, json=worker_reply)]
        ) as worker:
            response = self.client.post(ask, json=question)
            self.assertEqual(response.json(), dict(answer="Generated text", model="test-model", sources=hits))
            self.assertEqual(retrieve.call_args.args[2], [book["id"]])
            self.assertTrue(worker.call_args.args[1].endswith("/v1/chat/completions"))
            payload = worker.call_args.kwargs["json"]
            self.assertEqual(payload["model"], "test-model")
            self.assertIn("A new entry", payload["messages"][-1]["content"])
            self.assertIn(question["query"], payload["messages"][-1]["content"])
        with patch("mana.platform.knowledge.retrieve", return_value=[]), patch(
            "mana.platform.app.httpx.request", return_value=ready
        ) as worker:
            self.assertEqual(self.client.post(ask, json=question).status_code, 422)
            worker.assert_called_once()

    def test_starter_answer_language_follows_the_selected_example(self):
        import httpx

        instructions = []
        def worker(method, url, *, json, **kwargs):
            if url.endswith("/api/status"):
                return httpx.Response(200, json={"state":"ready", "model":{"id":"fixture"}})
            self.assertTrue(url.endswith("/v1/chat/completions"))
            instructions.append(json["messages"][0]["content"])
            return httpx.Response(200, json={"model":"fixture", "choices":[{"message":{"content":"ok"}}],
                                            "usage":{"prompt_tokens":1, "completion_tokens":1}})

        hits = [{"text":"RAM", "name":"Guide.md"}]
        with patch("mana.platform.knowledge.retrieve", return_value=hits), patch(
            "mana.platform.app.httpx.request", side_effect=worker
        ), TestClient(self.client.app, base_url="http://localhost", headers=self.client.headers) as client:
            for locale, language in [("zh-CN", "Simplified Chinese"), ("en", "English")]:
                book = client.get("/api/knowledge", params={"language":locale}).json()[0]
                flow = client.get("/api/workflows", params={"language":locale}).json()[0]
                client.post("/api/knowledge/" + book["id"] + "/answer", json={"query":"RAM?"}).raise_for_status()
                job = client.post("/api/workflows/" + flow["id"] + "/run").json()
                for _ in range(60):
                    job = client.get("/api/runs/" + job["id"]).json()
                    if job["status"] not in ("queued", "running"):
                        break
                    time.sleep(.05)
                self.assertEqual(job["status"], "done")
                self.assertEqual(len(instructions), 2)
                self.assertTrue(all(language in prompt for prompt in instructions))
                instructions.clear()

            own = client.post("/api/knowledge", json={"name":"My handbook", "profile":"test"}).json()
            client.post("/api/knowledge/" + own["id"] + "/answer", json={"query":"RAM?"}).raise_for_status()
            self.assertIn("user's language", instructions[-1])

    def test_knowledge_history_across_languages_is_private_paginated_and_read_only(self):
        import json
        store = self.client.app.state.store
        en = "/api/knowledge/" + self.client.get("/api/knowledge").json()[0]["id"]
        zh = "/api/knowledge/" + self.client.get("/api/knowledge?language=zh-CN").json()[0]["id"]
        custom = "/api/knowledge/" + self.client.post("/api/knowledge", json={"name":"private", "profile":"test"}).json()["id"]
        # Rows from the prior release use the same audit format.
        with store.db() as db:
            for tenant, user, base, status, note in [
                ("a", "one", en, 200, "keep"), ("b", "one", en, 200, "other tenant"),
                ("a", "other", zh, 200, "other member"), ("a", "one", zh, 409, "failed"),
                ("a", "one", custom, 200, "custom")
            ]:
                db.execute("INSERT INTO events(ts,tenant,user,method,path,status,ms,request,response) VALUES(1,?,?,'POST',?,?,0,?,?)",
                           (tenant, user, base + "/answer", status, json.dumps({"query":note}),
                            json.dumps({"model":"then-loaded","answer":note,"sources":[]})))
        with patch("mana.platform.knowledge.retrieve", return_value=[{"name":"doc.md","text":"original"}]):
            self.client.post(zh + "/search", json={"query":"new question"}).raise_for_status()
        with patch("mana.platform.app.httpx.request", side_effect=AssertionError("history attempted inference")):
            page = self.client.get(en + "/history", params={"limit":1}).json()
            self.assertEqual([(x["kind"],x["query"]) for x in page["items"]], [("search","new question")])
            prior = self.client.get(zh + "/history", params={"before":page["next_before"]}).json()
            self.assertEqual([x["answer"] for x in prior["items"]], ["keep"])
            self.assertIsNone(prior["next_before"])
            self.assertEqual([x["query"] for x in self.client.get(custom + "/history").json()["items"]], ["custom"])
            self.assertEqual(len(self.client.get(en + "/history").json()["items"]), 2)
        with store.db() as db:
            self.assertIsNone(db.execute("SELECT response FROM events WHERE path=? ORDER BY id DESC LIMIT 1",
                                         (en + "/history",)).fetchone()[0])

    def test_existing_starter_workflow_migration_preserves_user_edits(self):
        store = self.client.app.state.store
        for lang, edited in [("en", False), ("zh-CN", True)]:
            path = "/api/workflows?language=" + lang
            flow = self.client.get(path).json()[0]
            previous = dict(flow, nodes=flow["nodes"][:2])
            if edited:
                previous["nodes"][0]["text"] = "Custom question"
            store.put("a", "workflow", previous)
            marker = "mana-starter-v1-" + lang
            with store.db() as db:
                db.execute("UPDATE objects SET body='{}' WHERE tenant='a' AND kind='example-install' AND id=?", (marker,))
            expected = previous if edited else flow
            for _ in range(2):
                self.assertEqual(self.client.get(path).json(), [expected])

    def test_ingest_bind_chat_and_isolation(self):
        kb = self.client.post(
            "/api/knowledge", json={"name": "manual", "profile": "test"}
        ).json()["id"]
        buf = io.BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr(
                "word/document.xml",
                "<document><p><t>The storage budget is 16 GiB.</t></p></document>",
            )
        with patch(
            "mana.platform.knowledge.json_http",
            return_value={"data": [{"index": 0, "embedding": [1, 0]}]},
        ):
            res = self.client.post(
                "/api/knowledge/" + kb + "/documents",
                files={"file": ("manual.docx", buf.getvalue())},
            )
            self.assertEqual(res.status_code, 201, res.text)
            res = self.client.put("/api/bindings/app/demo", json={"knowledge": [kb]})
            self.assertEqual(res.status_code, 200, res.text)
            import httpx

            with patch(
                "mana.platform.app.httpx.request",
                return_value=httpx.Response(
                    200,
                    json={
                        "model": "test-model",
                        "choices": [{"message": {"content": "16 GiB"}}],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 4},
                    },
                ),
            ) as worker:
                r = self.client.post(
                    "/v1/chat/completions",
                    json={
                        "app": "demo",
                        "messages": [{"role": "user", "content": "how much?"}],
                    },
                )
                self.assertEqual(r.status_code, 200, r.text)
                self.assertIn(
                    "16 GiB", worker.call_args.kwargs["json"]["messages"][0]["content"]
                )
                self.assertEqual(len(r.json()["sources"]), 1)
        self.assertAlmostEqual(
            self.client.get("/api/admin/metrics").json()["usage"][0]["known_cost"],
            28e-6,
        )
        self.client.headers["Authorization"] = "Bearer " + "b" * 32
        tenant_books = self.client.get("/api/knowledge").json()
        self.assertEqual(len(tenant_books), 1)
        self.assertEqual(tenant_books[0]["sample_locale"], "en")
        self.assertNotEqual(tenant_books[0]["id"], kb)
        self.assertEqual(
            self.client.get("/api/knowledge/" + kb + "/documents").status_code, 404
        )
        self.assertEqual(self.client.get("/api/admin/logs").status_code, 403)

    def test_media_audit_tools_and_docs(self):
        r = self.client.post(
            "/api/files", files={"file": ("clip.mp4", b"video", "video/mp4")}
        )
        key = r.json()["id"]
        self.assertEqual(self.client.get("/api/files/" + key).content, b"video")
        log = self.client.get(
            "/api/admin/logs", params={"path": "/api/files", "status": 201}
        ).json()
        self.assertEqual(len(log), 1)
        self.assertNotIn("video/mp4", str(log[0]["request"]))
        self.assertEqual(
            self.client.delete(
                "/api/files/" + key, headers={"Origin": "https://untrusted.example"}
            ).status_code,
            403,
        )
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/api/workflows/{key}/run", schema["paths"])
        self.assertIn(
            "/swagger-assets/swagger-ui-bundle.js", self.client.get("/docs").text
        )
        self.client.headers["Authorization"] = "Bearer " + "b" * 32
        self.assertEqual(self.client.get("/api/files/" + key).status_code, 404)
        self.assertEqual(
            self.client.put(
                "/api/admin/tools", json={"disabled": ["exec_command"]}
            ).status_code,
            403,
        )

    def test_workflow_run_survives_restart_and_schedule_is_durable(self):
        nodes = [
            dict(id="a", kind="text", text="go"),
            dict(id="b", kind="condition", text="go", after=["a"]),
            dict(
                id="yes",
                kind="text",
                text="chosen",
                after=["b"],
                when=dict(node="b", equals=True),
            ),
            dict(
                id="no",
                kind="text",
                text="not chosen",
                after=["b"],
                when=dict(node="b", equals=False),
            ),
        ]
        flow = self.client.post(
            "/api/workflows", json=dict(name="route", nodes=nodes)
        ).json()["id"]
        run = self.client.post("/api/workflows/" + flow + "/run").json()["id"]
        schedule = self.client.post(
            "/api/schedules", json=dict(workflow=flow, interval_seconds=60)
        ).json()["id"]
        with self.client.app.state.store.db() as db:
            db.execute("UPDATE schedules SET due=?", (time.time() - 1,))
        with TestClient(
            build(self.cfg, self.root),
            base_url="http://localhost",
            headers=self.client.headers,
        ) as c:
            for _ in range(30):
                runs = c.get("/api/runs").json()
                if len(runs) == 2 and all(r["status"] == "done" for r in runs):
                    break
                time.sleep(0.12)
            self.assertEqual(len(runs), 2)
            first = next(r for r in runs if r["id"] == run)
            self.assertEqual(first["results"]["no"]["status"], "skipped")
            self.assertEqual(first["results"]["yes"]["status"], "done")
            self.assertEqual(c.delete("/api/schedules/" + schedule).status_code, 200)

    def test_token_cookie_and_rejected_malformed_dag(self):
        self.assertEqual(self.client.post("/auth/token").status_code, 200)
        del self.client.headers["Authorization"]
        self.assertEqual(self.client.get("/api/me").json()["user"], "one")
        self.assertEqual(
            self.client.post(
                "/api/workflows",
                json=dict(name="bad", nodes=[dict(id="x", kind="text", after=["x"])]),
            ).status_code,
            400,
        )
        self.client.post("/auth/logout")
        self.assertEqual(self.client.get("/api/me").status_code, 401)

    def test_real_local_semantic_when_weights_present(self):
        from mana.layout import project_path
        from mana.platform.knowledge import ingest, retrieve, signature

        path = project_path(".agent-models/embeddings")
        if not (path / "onnx/model_quantized.onnx").is_file():
            self.skipTest("local embedding weights missing")
        profile = dict(provider="local", model=str(path))
        s = self.client.app.state.store
        kb = s.put(
            "a",
            "kb",
            dict(profile="local", name="science", signature=signature(profile)),
        )["id"]
        ingest(
            s,
            "a",
            kb,
            "physics.txt",
            b"Planets orbit the Sun under gravity.",
            {"local": profile},
        )
        ingest(
            s,
            "a",
            kb,
            "food.txt",
            b"Recipes for baking cakes and cookies.",
            {"local": profile},
        )
        hits = retrieve(s, "a", [kb], "Why do planets orbit stars?", {"local": profile})
        self.assertIn("gravity", hits[0]["text"])


class WorkflowSemantics(unittest.TestCase):
    def test_independent_nodes_really_overlap(self):
        barrier = threading.Barrier(2)

        def operation(node, values):
            barrier.wait(2)
            return node["id"]

        rows = execute(
            [dict(id="a", kind="text"), dict(id="b", kind="text")],
            operation,
            threading.Event(),
        )
        self.assertEqual(set(rows), {"a", "b"})
