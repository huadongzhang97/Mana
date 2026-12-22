"""Offline wire tests. All requests terminate on a local fixture."""
from contextlib import contextmanager, ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import asyncio
import json
import os
import tempfile
import threading
import time
import unittest
import uuid

from mana.platform.external_model import Connection, ConnectionSettings, complete, stream_completion
from mana.platform.provider_catalog import endpoint, hints
from mana.platform.provider_wire import request, Reply
from tests.test_personal_sharing import workspace

try:
    from playwright.sync_api import sync_playwright, Error, expect
except ImportError:
    sync_playwright=None


class API(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def send_result(self,data):
        raw=json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self.server.requests.append((self.path,self.headers,{}))
        if self.path.startswith("/v1beta/models"):
            return self.send_result(dict(models=[
                dict(name="models/gemini-3-flash-preview",inputTokenLimit=55555,
                     supportedGenerationMethods=["generateContent"]),
                dict(name="models/embed",supportedGenerationMethods=["embedContent"])]))
        if self.headers.get("x-api-key"):
            return self.send_result(dict(data=[dict(id="claude-sonnet-4-6",max_input_tokens=77777,
                capabilities=dict(image_input=dict(supported=True),
                                  effort=dict(low=dict(supported=True),max=dict(supported=False))))]))
        self.send_result(dict(data=[dict(id="proxy-chat",context_length=60000,
                reasoning_efforts=["low","high"],supported_parameters=["tools"],
                architecture={"input_modalities":["text","image"]})]))

    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path,self.headers,body))
        if self.server.tools:
            gemini="contents" in body
            definitions=body.get("tools") or []
            if gemini and definitions:
                definitions=definitions[0]["functionDeclarations"]
            names=[tool["name"] for tool in definitions]
            text=json.dumps(body.get("contents",body.get("messages")))
            tool="use_workspace_tools" if "use_workspace_tools" in names else "list_files"
            returned="functionResponse" in text or "tool_result" in text
            if gemini:
                part=dict(text="Done") if returned else dict(functionCall=dict(name=tool,args={}),thoughtSignature="opaque")
                return self.send_result(dict(candidates=[dict(content=dict(parts=[part]),finishReason="STOP")]))
            part=dict(type="text",text="Done") if returned else dict(type="tool_use",id="toolu_101",name=tool,input={})
            return self.send_result(dict(type="message",content=[part],stop_reason="end_turn" if returned else "tool_use"))
        if self.path.startswith("/v1beta/models/"):
            def gem(text,done=False):
                return dict(candidates=[dict(content=dict(parts=[dict(text=text)]),
                                             **({"finishReason":"STOP"} if done else {}))],
                            usageMetadata=dict(promptTokenCount=5,candidatesTokenCount=2))
            if "streamGenerateContent" not in self.path:
                return self.send_result(gem("OK",True))
            events=[gem("你"),gem("好",True)]
        elif self.path=="/v1/messages":
            if not body.get("stream"):
                return self.send_result(dict(type="message",content=[dict(type="text",text="OK")],stop_reason="end_turn"))
            events=[dict(type="message_start",message=dict(usage=dict(input_tokens=5))),
                    dict(type="content_block_start",index=0,content_block=dict(type="text",text="")),
                    *[dict(type="content_block_delta",index=0,delta=dict(type="text_delta",text=s)) for s in "你好"],
                    dict(type="message_delta",delta=dict(stop_reason="end_turn"),usage=dict(output_tokens=2)),
                    dict(type="message_stop")]
        else:
            if not body.get("stream"):
                return self.send_result(dict(choices=[dict(message=dict(content="OK"),finish_reason="stop")]))
            events=[dict(choices=[dict(delta=dict(content=s))]) for s in "你好"]
            events.extend([dict(choices=[dict(delta={},finish_reason="length" if getattr(self.server,"cut",False) else "stop")]),
                           dict(choices=[],usage=dict(prompt_tokens=5,completion_tokens=2)),"[DONE]"])
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream; charset=utf-8")
        self.end_headers()
        for event in events:
            raw=event if isinstance(event,str) else json.dumps(event,ensure_ascii=False)
            block=("data: "+raw+"\r\n\r\n").encode()
            pos=block.find("你".encode())+1
            self.wfile.write(block[:pos])
            self.wfile.write(block[pos:])
            self.wfile.flush()
            if self.server.hold and pos:
                self.server.release.wait(10)
                return


@contextmanager
def fixture():
    with ThreadingHTTPServer(("127.0.0.1",0),API) as server:
        server.requests=[]
        server.base=f"http://127.0.0.1:{server.server_port}"
        server.release=threading.Event()
        server.hold=False
        server.tools=False
        thread=threading.Thread(target=server.serve_forever,daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.release.set()
            server.shutdown()
            thread.join()


class ProviderTests(unittest.TestCase):
    def test_history_consent_truncation_and_budget(self):
        with tempfile.TemporaryDirectory() as temp, fixture() as server, workspace(Path(temp)) as client:
            def select(name):
                response=client.put("/api/settings/model-connection",json=dict(source="external",url=server.base+"/v1",
                                    model=name,protocol="openai",context=4096))
                response.raise_for_status()
                return response.json()["id"]
            key=str(uuid.uuid4())
            route="/api/chats/"+key
            def turn(model,parent=None,content="hello",**kwargs):
                return client.post(route+"/turns",json=dict(id=str(uuid.uuid4()),model=model,
                    content=content,parent=parent,conversation=key,**kwargs),headers={"Accept":"text/event-stream"})
            server.cut=True
            first=select("first")
            turn(first,content="private draft",max_tokens=1024).raise_for_status()
            last=client.get(route).json()["turns"][-1]
            self.assertEqual(last["finish_reason"],"length")
            self.assertEqual(server.requests[-1][2]["max_tokens"],1024)
            server.cut=False
            second=select("second")
            count=len(server.requests)
            self.assertEqual(turn(second,last["id"]).status_code,409)
            self.assertEqual(client.post(route+"/compact",json={"model":second}).status_code,409)
            self.assertEqual(turn(second,last["id"],share_history_with=first).status_code,409)
            self.assertEqual(len(server.requests),count)
            turn(second,last["id"],share_history_with=second).raise_for_status()
            self.assertIn("private draft",str(server.requests[-1][2]))
            last=client.get(route).json()["turns"][-1]
            self.assertNotIn("finish_reason",last)
            count=len(server.requests)
            response=turn(second,last["id"],content="word "*8000)
            self.assertIn("budget",response.text)
            self.assertEqual(len(server.requests),count)

    def test_native_agent_handoff_and_effort(self):
        from fastapi.testclient import TestClient
        from mana.platform.app import build
        from mana.platform.local_worker import personal_worker
        with tempfile.TemporaryDirectory() as tmp, fixture() as server, ExitStack() as stack:
            server.tools=True
            root=Path(tmp)
            worker=stack.enter_context(personal_worker(root,[],root/"work",None))
            cfg=dict(personal=True,origin="http://127.0.0.1:17431",accounts={"personal":{"tenant":"personal","admin":True}},
                     tenants={"personal":worker},embeddings={"local":{"provider":"openai","model":"test"}})
            client=stack.enter_context(TestClient(build(cfg,root,local_access=True),base_url=cfg["origin"]))
            for protocol,model in [("gemini","gemini-3-flash-preview"),("anthropic","claude-sonnet-4-6")]:
                server.requests.clear()
                link=client.put("/api/settings/model-connection",json=dict(source="external",url=server.base+"/v1",
                            model=model,protocol=protocol,tools=True))
                link.raise_for_status()
                chat=str(uuid.uuid4())
                r=client.post("/api/chats/"+chat+"/turns",json=dict(model=link.json()["id"],workspace_tools=True,
                        id=str(uuid.uuid4()),content="List files",conversation=chat,reasoning_effort="high"),
                        headers={"Accept":"text/event-stream"})
                self.assertNotIn('"error":',r.text)
                task=client.get("/api/chats/"+chat).json()["turns"][-1]["tool_session"]
                for _ in range(160):
                    job=client.get("/api/agents/"+task).json()
                    if job["status"] not in ("queued","running","waiting"):
                        break
                    time.sleep(.1)
                self.assertEqual(job["status"],"completed",str(job.get("result",{}))[:600])
                self.assertGreaterEqual(len(server.requests),3)
                for _,_,body in server.requests:
                    if protocol=="gemini":
                        self.assertEqual(body["generationConfig"]["thinkingConfig"]["thinkingLevel"],"HIGH")
                    else:
                        self.assertEqual(body["output_config"]["effort"],"high")
                final=json.dumps(server.requests[-1][2])
                self.assertIn("functionResponse" if protocol=="gemini" else "tool_result",final)
                if protocol=="gemini":
                    self.assertIn("opaque",final)

    def test_catalog_chat_and_stream(self):
        async def exercise():
            with tempfile.TemporaryDirectory() as tmp, fixture() as server:
                conn=Connection(tmp)
                for protocol,auth,key,path,ctx,effort in [
                    ("openai","Authorization","Bearer sample","/v1",60000,"high"),
                    ("anthropic","x-api-key","sample","/v1",77777,"low"),
                    ("gemini","x-goog-api-key","sample","/v1beta",55555,"medium")]:
                    draft=ConnectionSettings(source="external",protocol=protocol,url=server.base+path,api_key="sample")
                    rows=conn.inspect(draft,"models")["models"]
                    self.assertEqual(len(rows),1)
                    hint=rows[0]
                    self.assertEqual(hint["context"],ctx)
                    self.assertTrue(hint["tools"] and hint["vision"])
                    self.assertIn(effort,hint["efforts"])
                    draft.model=hint["id"]
                    draft.reasoning_efforts=hint["efforts"]
                    self.assertTrue(conn.inspect(draft,"test")["ok"])
                    stored=conn.save(draft)
                    self.assertNotIn("sample",json.dumps(stored))
                    cfg=conn.resolve(stored["id"])
                    payload=dict(messages=[dict(role="system",content="system"),dict(role="user",content="hello")],
                                 max_tokens=100,reasoning_effort=effort)
                    self.assertEqual(complete(cfg,payload)["choices"][0]["message"]["content"],"OK")
                    parts=[part async for part in stream_completion(cfg,payload)]
                    self.assertEqual([p["delta"] for p in parts[:-1]],["你","好"])
                    result=parts[-1]["result"]
                    self.assertEqual(result["choices"][0]["message"]["content"],"你好")
                    self.assertEqual(result["usage"]["prompt_tokens"],5)
                    self.assertEqual(result["usage"]["completion_tokens"],2)
                    for _,headers,_ in server.requests[-4:]:
                        self.assertEqual(headers[auth],key)
                    url,headers,data=server.requests[-1]
                    if protocol=="gemini":
                        self.assertTrue(url.endswith(":streamGenerateContent?alt=sse"))
                        self.assertEqual(data["generationConfig"]["thinkingConfig"]["thinkingLevel"],"MEDIUM")
                        self.assertIn("systemInstruction",data)
                    elif protocol=="anthropic":
                        self.assertEqual(data["output_config"]["effort"],"low")
                        self.assertEqual(data["system"],"system")
                        self.assertEqual(headers["anthropic-version"],"2023-06-01")
                    else:
                        self.assertEqual(data["reasoning_effort"],"high")
                self.assertEqual(len(stored["profiles"]),3)
        asyncio.run(exercise())

    def test_live_delivery_and_cancellation(self):
        async def exercise():
            with fixture() as server:
                server.hold=True
                cfg=dict(endpoint(server.base+"/v1","openai"),model="example")
                stream=stream_completion(cfg,dict(messages=[dict(role="user",content="hi")],max_tokens=50))
                first=await asyncio.wait_for(stream.__anext__(),5)
                self.assertEqual(first,{"delta":"你"})
                await asyncio.wait_for(stream.aclose(),2)
        asyncio.run(exercise())

    def test_profile_migration_key_scope_and_switching(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=Connection(tmp)
            legacy=dict(source="external",id="mana-api-old",url="https://proxy.invalid/v1/chat/completions",
                        api_key="legacy",context=8192,model="alpha",tools=False,image_inputs=False)
            c.store.write(c.spec,legacy)
            c=Connection(tmp)
            self.assertEqual(c.resolve("mana-api-old")["api_key"],"legacy")
            b=c.save(ConnectionSettings(source="external",url="https://proxy.invalid/v1",model="beta"))
            self.assertEqual(c.resolve(b["id"])["api_key"],"legacy")
            for addr in ("https://proxy.invalid/v2","https://other.invalid/v1"):
                self.assertFalse(c.draft(ConnectionSettings(source="external",url=addr,model="b"))["api_key"])
            c=Connection(tmp)
            self.assertEqual(c.select("mana-api-old")["model"],"alpha")
            c.forget("mana-api-old")
            self.assertEqual(c.public()["source"],"local")
            self.assertEqual(len(c.public()["profiles"]),1)
            self.assertNotIn("legacy",json.dumps(c.public()))
            with self.assertRaises(ValueError):
                c.select("mana-api-old")

    def test_known_hosts_and_defaults(self):
        self.assertEqual(endpoint("https://api.anthropic.com","auto")["url"],"https://api.anthropic.com/v1/messages")
        self.assertEqual(endpoint("https://generativelanguage.googleapis.com/v1beta/openai","auto")["protocol"],"openai")
        self.assertEqual(endpoint("https://api.anthropic.com.invalid/v1","auto")["protocol"],"openai")
        cfg=dict(endpoint("https://api.deepseek.com/v1","auto"),model="deepseek-v4-flash")
        self.assertIn("high",hints(cfg,cfg["model"])["efforts"])
        self.assertEqual(request(cfg,dict(reasoning_effort="off"))[2]["thinking"],{"type":"disabled"})
        self.assertNotIn("reasoning_effort",request(cfg,dict())[2])
        self.assertIsNone(hints(cfg,"unknown")["vision"])
        self.assertFalse(hints(cfg,"unknown")["efforts_known"])
        empty=hints(cfg,cfg["model"],{"reasoning_efforts":[]})
        self.assertTrue(empty["efforts_known"])
        self.assertEqual(empty["efforts"],[])

    def test_tool_result_images_and_fragmented_arguments(self):
        messages=[dict(role="user",content="please read"),
                  dict(role="assistant",content="",tool_calls=[dict(id="call1",function=dict(
                       name="read_file",arguments='{"path":"x"}'),signature="signed")]),
                  dict(role="tool",tool_call_id="call1",content="text"),
                  dict(role="user",content=[dict(type="image_url",image_url={"url":"data:image/jpeg;base64,YQ=="})])]
        payload=dict(messages=messages,max_tokens=4096,tools=[dict(function=dict(name="read_file",parameters={"type":"object"}))])
        for protocol in ("gemini","anthropic","openai"):
            cfg=dict(endpoint("https://example.org/v1",protocol),model="fixture")
            data=request(cfg,payload)[2]
            reply=Reply(cfg)
            if protocol=="gemini":
                self.assertEqual(data["contents"][1]["parts"][0]["thoughtSignature"],"signed")
                self.assertEqual(data["contents"][2]["parts"][0]["functionResponse"]["name"],"read_file")
                self.assertIn("inlineData",data["contents"][2]["parts"][1])
                reply.feed(dict(candidates=[dict(finishReason="STOP",content=dict(parts=[
                    dict(functionCall=dict(name="read_file",args={"path":"x"}),thoughtSignature="signed")]))]))
            elif protocol=="anthropic":
                self.assertEqual(data["messages"][2]["content"][0]["type"],"tool_result")
                self.assertEqual(data["messages"][2]["content"][1]["type"],"image")
                reply.feed(dict(type="content_block_start",index=1,content_block=dict(type="tool_use",id="1",name="read_file")))
                for s in ['{"path":','"x"}']:
                    reply.feed(dict(type="content_block_delta",index=1,delta=dict(partial_json=s)))
                reply.feed(dict(type="message_delta",delta=dict(stop_reason="tool_use")))
            else:
                for s in ['{"path":','"x"}']:
                    reply.feed(dict(choices=[dict(delta=dict(tool_calls=[dict(index=0,function=dict(arguments=s))]),
                                                  finish_reason="tool_calls")]))
            answer=reply.finish()["choices"][0]
            self.assertEqual(answer["finish_reason"],"tool_calls")
            self.assertEqual(json.loads(answer["message"]["tool_calls"][0]["function"]["arguments"]),{"path":"x"})

    @unittest.skipUnless(sync_playwright,"requires Playwright")
    def test_api_profiles_browser(self):
        with ExitStack() as stack:
            root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
            server=stack.enter_context(fixture())
            host=stack.enter_context(workspace(root))
            pw=stack.enter_context(sync_playwright())
            try:
                browser=stack.enter_context(pw.chromium.launch(channel="msedge" if os.name=="nt" else None))
            except Error as exc:
                if "Executable doesn't exist" in str(exc):
                    self.skipTest("Chromium is unavailable")
                raise
            page=browser.new_page(locale="en-US")
            page.set_default_timeout(8000)
            page.goto(str(host.base_url))
            page.locator("#preferences").click()
            page.locator("#model-source").select_option("external")
            # Capabilities and the preview use local hints only, without a remote probe.
            page.locator("#external-preset").select_option("OpenAI")
            page.locator("#external-id").fill("gpt-5.4")
            expect(page.locator("#external-efforts input")).to_have_count(5)
            self.assertEqual(page.locator("#external-efforts input").evaluate_all("xs=>xs.map(x=>x.value)"),
                             ["none","low","medium","high","xhigh"])
            page.locator("#external-id").fill("gpt-4o")
            expect(page.locator("#external-info")).to_contain_text("Model default")
            expect(page.locator("#external-levels")).to_be_hidden()
            page.locator("#external-preset").select_option("")
            for protocol,model in [("openai","proxy-chat"),("gemini","gemini-3-flash-preview")]:
                if protocol=="gemini":
                    page.locator("#saved-connection").select_option("")
                page.locator("#external-url").fill(server.base+("/v1" if protocol=="openai" else "/v1beta"))
                page.locator("#external-protocol").select_option(protocol)
                page.locator("#external-key").fill("sample")
                page.locator("#external-list").click()
                page.locator("#external-models").select_option(model)
                expect(page.locator("#external-context")).to_have_value("60000" if protocol=="openai" else "55555")
                expected=["low","high"] if protocol=="openai" else ["minimal","low","medium","high"]
                checkboxes=page.locator("#external-efforts input")
                expect(checkboxes).to_have_count(len(expected))
                self.assertEqual(checkboxes.evaluate_all("xs=>xs.map(x=>x.value)"),expected)
                page.locator("#external-test").click()
                expect(page.locator("#external-status")).to_contain_text("passed")
                page.locator("#external-form button[type=submit]").click()
                expect(page.locator("#external-status")).to_contain_text(model)
                expect(page.locator("#external-info")).to_contain_text("60000" if protocol=="openai" else "55555")
            page.locator("#settings-dialog [data-close]").click()
            expect(page.locator("#connection-label")).to_contain_text("gemini-3-flash-preview")
            page.locator("#reasoning-effort").select_option("medium")
            expect(page.locator("#effort-label")).to_have_text("Medium")
            page.locator("#chat-connection").select_option(index=1)
            expect(page.locator("#chat-connection")).to_be_enabled()
            expect(page.locator("#reasoning-effort")).to_have_value("")
            expect(page.locator("#connection-label")).to_contain_text("proxy-chat")
            for width in (1360,390,320):
                page.set_viewport_size(dict(width=width,height=820))
                box=page.locator("#composer").bounding_box()
                model=page.locator("#connection-bar").bounding_box()
                effort=page.locator("#effort-bar").bounding_box()
                self.assertLess(abs(model["y"]-effort["y"]),1)
                self.assertLess(model["x"]+model["width"],effort["x"])
                self.assertLessEqual(box["x"]+box["width"],width)
                self.assertLess(effort["x"]+effort["width"],page.locator("#send").bounding_box()["x"])
                for selector in ("#connection-bar span:visible","#effort-bar span:visible"):
                    label=page.locator(selector).bounding_box()
                    self.assertGreater(label["height"],10)
                    self.assertGreater(label["width"],16)
            page.set_viewport_size(dict(width=1360,height=820))
            page.locator("#reasoning-effort").select_option("high")
            server.cut=True
            page.locator("#reply-limit").select_option("1024")
            page.locator("#prompt").fill("Hello")
            page.locator("#prompt").press("Enter")
            expect(page.locator("#messages")).to_contain_text("你好")
            self.assertEqual(server.requests[-1][2]["reasoning_effort"],"high")
            self.assertNotIn("sample",json.dumps(host.get("/api/models").json()["api_connection"]))
            expect(page.locator(".reply-cut")).to_be_visible()
            self.assertEqual(server.requests[-1][2]["max_tokens"],1024)
            server.cut=False
            page.locator(".reply-cut button").click()
            expect(page.locator("#messages .assistant")).to_have_count(2)
            page.locator("#chat-connection").select_option(index=2)
            expect(page.locator("#connection-label")).to_contain_text("gemini")
            expect(page.locator("#reply-limit")).to_have_value("512")
            page.locator("#prompt").fill("New topic")
            page.locator("#prompt").press("Enter")
            expect(page.locator("#share-history")).to_be_visible()
            sent=len(server.requests)
            page.keyboard.press("Escape")
            expect(page.locator("#share-history")).to_be_hidden()
            expect(page.locator("#prompt")).to_have_value("New topic")
            page.locator("#prompt").press("Enter")
            expect(page.locator("#share-history")).to_be_visible()
            # Retry in the same task, before the first dialog's queued close event.
            page.locator("#share-history").evaluate("""dialog => new Promise(resolve => {
                dialog.addEventListener("close", () => resolve(), {once:true});
                dialog.querySelector("button[value=cancel]").click();
                document.querySelector("#prompt").dispatchEvent(
                    new KeyboardEvent("keydown", {key:"Enter", bubbles:true, cancelable:true}));
            })""")
            expect(page.locator("#prompt")).to_have_value("New topic")
            expect(page.locator("#share-history")).to_be_visible()
            self.assertEqual(len(server.requests),sent)
            page.locator("#share-new").click()
            expect(page.locator("#messages .assistant")).to_have_count(1)
            expect(page.locator("#messages")).to_contain_text("你好")
            self.assertEqual(len(server.requests),sent+1)
            self.assertIn("gemini-3-flash-preview",server.requests[-1][0])
            self.assertIn("New topic",str(server.requests[-1][2]))
            self.assertNotIn("Hello",str(server.requests[-1][2]))
