from contextlib import ExitStack
from unittest.mock import patch
import json
import os
import socket
import tempfile
import threading
import time
import unittest
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from fastapi.testclient import TestClient
from mana.agent.advanced_config import secure_url
from mana.platform.app import build
from mana.platform.external_model import Connection, ConnectionSettings
from mana.platform.local_worker import personal_worker


class Endpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, self.headers.get("Authorization"), body))
        names = {tool["function"]["name"] for tool in body.get("tools", [])}
        message = {"role":"assistant","content":"fixture answer"}
        if "use_workspace_tools" in names or ("list_files" in names and body["messages"][-1]["role"] != "tool"):
            name = "use_workspace_tools" if "use_workspace_tools" in names else "list_files"
            message.update(content=None,tool_calls=[{"id":"one","type":"function","function":{
                "name":name, "arguments":"{}"}}])
        reason = "tool_calls" if message.get("tool_calls") else "stop"
        data=json.dumps(dict(model=body["model"],choices=[dict(message=message,finish_reason=reason)],
                             usage=dict(prompt_tokens=12,completion_tokens=6))).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ExternalModelTests(unittest.TestCase):
    def test_desktop_observation_sends_only_the_latest_approved_frame(self):
        from PIL import Image
        from mana.agent.api_engine import ApiEngine
        from mana.agent.extended_tools import AgentTools
        from mana.agent.state import tool_message
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            directory=root/('a'*32)
            directory.mkdir()
            approvals=[]
            def decide(kind, data):
                approvals.append(data)
                return {'approved':len(approvals)==1}
            tools=AgentTools(dict(workspace=tmp, permission_mode='full', extensions={'desktop':True},
                model={'capabilities':{'image_input':True}, 'image_provider':'fixture.local'}), directory, decide)
            tools._desktop_windows={'game'}
            tools._desktop_labels={'game':'Game'}
            def capture(method, **params):
                if params.get('output'):
                    Image.new('RGB',(12,12),'blue').save(params['output'])
                return dict(observation='state', title='Game', controls=[], focused=True)
            tools._desktop_request=capture
            call=dict(id='one',function=dict(name='desktop_observe',arguments={'window':'game'}))
            approved=tools.execute(call)
            self.assertEqual(approved['model_image_status'],'attached')
            self.assertEqual(approvals[0]['image_provider'],'fixture.local')
            self.assertEqual(approvals[0]['target_window'],'Game')
            engine=ApiEngine(None,'fixture',None)
            engine.image_path=tools.artifact_path
            first=tool_message(call,approved)
            self.assertEqual(engine.model_messages([first],{'image_inputs':True})[-1]['role'],'user')
            denied=tools.execute(dict(call,id='two'))
            self.assertTrue(denied['ok'])
            self.assertEqual(denied['model_image_status'],'denied')
            messages=[first,tool_message(dict(call,id='two'),denied)]
            self.assertEqual(len(engine.model_messages(messages,{'image_inputs':True})),2)
            self.assertNotIn('base64,',json.dumps(messages))
            tools.close()

    def test_visual_pixels_require_approval_and_remain_outside_the_transcript(self):
        from PIL import Image
        from mana.agent.api_engine import ApiEngine
        from mana.agent.artifacts import reserve,register
        from mana.agent.extended_tools import AgentTools
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            directory=root/('a'*32)
            directory.mkdir()
            source=reserve(directory,'capture.png')
            Image.new('RGB',(12,12),'blue').save(source)
            image=register(directory,source,'capture.png')
            allowed=False
            requests=[]
            def approve(kind,payload):
                requests.append((kind,payload))
                return {'approved':allowed}
            tools=AgentTools(dict(workspace=tmp,permission_mode='full',model={
                'capabilities':{'image_input':True},'image_provider':'fixture.local'}),directory,approve)
            def call():
                return tools.execute(dict(id='test',function=dict(name='view_image',
                    arguments={'path':'@artifact/'+image['name']})))
            self.assertFalse(call()['ok'])
            self.assertEqual(requests[-1][1]['image_provider'],'fixture.local')
            allowed=True
            result=call()
            self.assertTrue(result['ok'],result)
            messages=[dict(role='tool',tool_call_id='test',content=json.dumps(result),mana_image=result['mana_image']),
                      dict(role='tool',tool_call_id='other',content='{}')]
            engine=ApiEngine(None,'fixture',None)
            engine.image_path=tools.artifact_path
            self.assertEqual(len(engine.model_messages(messages,{'image_inputs':False})),2)
            rows=engine.model_messages(messages,{'image_inputs':True})
            self.assertEqual([row['role'] for row in rows],['tool','tool','user'])
            self.assertTrue(rows[-1]['content'][1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
            self.assertNotIn('base64,',json.dumps(messages))
            tools.close()

    def test_private_http_is_scoped_to_the_external_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            connection = Connection(tmp)
            def save(url):
                return connection.save(ConnectionSettings(source="external", url=url, model="fixture"))
            for host in ("10.10.0.4", "172.31.255.4", "192.168.10.8", "169.254.8.20"):
                url = f"http://{host}:4242/v1"
                with self.subTest(url=url):
                    self.assertEqual(save(url)["url"], url + "/chat/completions")
                    with self.assertRaises(ValueError):
                        secure_url(url)  # Other Agent integrations still require HTTPS.
            for url in ("http://172.32.0.1/v1", "http://8.8.8.8/v1", "http://model.example/v1",
                        "http://user@192.168.1.2/v1", "http://192.168.1.2/v1?q=x",
                        "http://192.168.1.2/v1#fragment", "ftp://192.168.1.2/v1"):
                with self.subTest(url=url), self.assertRaises(ValueError):
                    save(url)
            self.assertEqual(save("http://127.0.0.1/v1")["url"], "http://127.0.0.1/v1/chat/completions")

    def test_connection_secret_scope_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = Connection(tmp)
            def save(url,key=None):
                return conn.save(ConnectionSettings(source="external",url=url,model="demo",api_key=key))
            with self.assertRaises(ValueError):
                save("http://example.org/v1")
            one=save("https://first.example/v1","fixture-credential")
            self.assertNotIn("fixture-credential",json.dumps(one))
            self.assertEqual(Connection(tmp).resolve(one["id"])["api_key"],"fixture-credential")
            self.assertTrue(save(one["url"])["has_key"])
            two=save("https://second.example/v1")
            self.assertFalse(two["has_key"])
            with self.assertRaises(ValueError):conn.resolve(one["id"])
            conn.forget()
            self.assertEqual(Connection(tmp).public(),{"source":"local","has_key":False})

    def test_chat_and_local_tool_loop_without_loaded_weights(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1",0),Endpoint) as server, ExitStack() as cleanup:
            # Route just the peer's test address to loopback; no LAN adapter is needed in CI.
            peer = "192.168.27.41"
            getaddrinfo = socket.getaddrinfo
            def resolve(host, *args, **kwargs):
                return getaddrinfo("127.0.0.1" if host == peer else host, *args, **kwargs)
            cleanup.enter_context(patch.object(socket, "getaddrinfo", side_effect=resolve))
            # Async transports connect directly to numeric IPs without a DNS lookup.
            import anyio
            connect_tcp = anyio.connect_tcp
            async def connect(remote_host, *args, **kwargs):
                return await connect_tcp("127.0.0.1" if remote_host == peer else remote_host, *args, **kwargs)
            cleanup.enter_context(patch.object(anyio, "connect_tcp", connect))
            cleanup.enter_context(patch.dict(os.environ, {
                "http_proxy":"http://127.0.0.1:1", "no_proxy":"127.0.0.1,localhost"}))
            server.requests=[]
            threading.Thread(target=server.serve_forever,daemon=True).start()
            cleanup.callback(server.shutdown)
            root=Path(tmp)
            with personal_worker(root, [], root/"work",None) as worker:
                cfg=dict(personal=True,origin="http://127.0.0.1:17431",accounts={"personal":{"tenant":"personal","admin":True}},
                         tenants={"personal":worker},embeddings={"local":{"provider":"openai","model":"retrieval-fixture"}})
                with TestClient(build(cfg,root,local_access=True),base_url=cfg["origin"]) as client:
                    url=f"http://{peer}:{server.server_port}/v1"
                    route="/api/settings/model-connection"
                    def configure(tools):
                        resp=client.put(route,json=dict(source="external",url=url,model="fixture",api_key="fixture-key",tools=tools))
                        self.assertEqual(resp.status_code,200,resp.text)
                        return resp.json()["id"]
                    model=configure(False)
                    self.assertIsNone(client.get("/api/status").json().get("model"))
                    def turn(stream=False):
                        chat=str(uuid.uuid4())
                        response=client.post("/api/chats/"+chat+"/turns",json=dict(model=model,workspace_tools=True,
                            id=str(uuid.uuid4()),content="List files",conversation=chat),
                            headers={"Accept":"text/event-stream"} if stream else {})
                        self.assertEqual(response.status_code,200,response.text[:400])
                        if stream:
                            self.assertNotIn('"error":',response.text)
                        return client.get("/api/chats/"+chat).json()["turns"][-1]
                    self.assertEqual(turn()["answer"]["content"],"fixture answer")
                    self.assertFalse(server.requests[-1][2].get("tools"))
                    book=client.post("/api/knowledge",json={"name":"Documents"}).json()["id"]
                    hits=[{"file":"demo.txt","text":"Lookup content"}]
                    with patch("mana.platform.knowledge.retrieve",return_value=hits):
                        answer=client.post(f"/api/knowledge/{book}/answer",json={"query":"Lookup","model":model})
                    self.assertEqual(answer.status_code,200,answer.text)
                    self.assertEqual(answer.json()["sources"],hits)
                    self.assertEqual(answer.json()["answer"],"fixture answer")
                    self.assertIn("Lookup content",server.requests[-1][2]["messages"][-1]["content"])

                    flow=client.post("/api/workflows",json={"name":"Demo","nodes":[
                        {"id":"ask","kind":"chat","text":"Answer"}]}).json()["id"]
                    run=client.post(f"/api/workflows/{flow}/run",json={"model":model})
                    self.assertEqual(run.status_code,202,run.text)
                    for _ in range(100):
                        result=client.get("/api/runs/"+run.json()["id"]).json()
                        if result["status"] in ("done","failed"):break
                        time.sleep(.1)
                    self.assertEqual(result.get("results",{}).get("ask",{}).get("value"),"fixture answer",result)
                    for extra in ({"model":model},{}):
                        scheduled=client.post("/api/schedules",json={"interval_seconds":3600,"workflow":flow,**extra})
                        self.assertEqual(scheduled.status_code,201,scheduled.text)
                    self.assertEqual({s["model"] for s in client.get("/api/schedules").json()},{model,None})
                    # The interactive picker must not redirect or invalidate a scheduled job.
                    client.put(route,json={"source":"local"}).raise_for_status()
                    with client.app.state.store.db() as db:
                        db.execute("UPDATE schedules SET due=? WHERE model=?",(time.time()-1,model))
                    for _ in range(120):
                        triggered=[r for r in client.get("/api/runs").json()
                                   if r["workflow"]==flow and r["id"]!=run.json()["id"] and r["status"]=="done"]
                        if triggered:break
                        time.sleep(.1)
                    self.assertEqual([r["results"]["ask"]["value"] for r in triggered],["fixture answer"])
                    self.assertEqual(configure(True),model)
                    task=turn(True)["tool_session"]
                    for i in range(200):
                        job=client.get("/api/agents/"+task).json()
                        if job["status"] not in ("queued","running","waiting"):break
                        time.sleep(.1)
                    self.assertEqual(job["status"],"completed",str(job.get("result",{}))[:700])
                    self.assertTrue(any(r[2]["messages"][-1]["role"]=="tool" for r in server.requests))
                    self.assertTrue(all(path=="/v1/chat/completions" and key=="Bearer fixture-key"
                                        for path,key,body in server.requests))
                    self.assertNotIn("fixture-key",client.get("/api/models").text)
                    self.assertIsNone(client.get("/api/status").json().get("model"))
                    self.assertEqual(client.put(route,json={"source":"local"}).json()["source"],"local")
                    self.assertEqual(client.delete(route).json()["has_key"],False)
