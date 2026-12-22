from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import time
import unittest
import uuid
from unittest.mock import patch

from fastapi.testclient import TestClient

from mana.platform.app import build
from mana.platform.bot_channels import BotAPI, ChannelConfig

from mana.platform.local_worker import personal_worker
from mana.platform.message_gateway import Gateway
from mana.platform.personal_context import PersonalContext
from mana.platform.store import Store
from tests.test_external_model import Endpoint

OWNER = dict(tenant="personal",user="personal",admin=True)
BOT = dict(provider="telegram",name="My bot",recipient="123",secret="777:fake_bot_fixture_token")

class Provider:
    def __init__(self):
        self.messages = []
        self.updates = []
        self.fail = False
    def poll(self, channel, secret, cursor):
        return list(self.updates),dict(offset=1)
    def send(self, channel, secret, text, key):
        if self.fail:
            raise ValueError("Temporary failure")
        self.messages.append((channel["recipient"],text,key))

def wait_for(check):
    until=time.monotonic()+22
    while time.monotonic()<until:
        value=check()
        if value:return value
        time.sleep(.1)
    raise AssertionError("Timed out waiting for "+str(check))

class PersonalAutomationTests(unittest.TestCase):
    def test_chat_skills_channel_and_scheduled_delivery(self):
        with ExitStack() as stack:
            root=Path(stack.enter_context(TemporaryDirectory()))
            remote=stack.enter_context(ThreadingHTTPServer(("127.0.0.1",0),Endpoint))
            remote.requests=[]
            thread=Thread(target=remote.serve_forever,daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(remote.shutdown)
            worker=stack.enter_context(personal_worker(root,[],root/"files",None))
            cfg=dict(personal=True,origin="http://127.0.0.1:17800",accounts={"personal":OWNER},tenants={"personal":worker},embeddings={})
            app=build(cfg,root,local_access=True)
            fake=Provider()
            app.state.gateway.transport=fake
            client=stack.enter_context(TestClient(app,base_url=cfg["origin"]))
            model=client.put("/api/settings/model-connection",json=dict(source="external",model="example",url=f"http://127.0.0.1:{remote.server_port}/v1")).json()["id"]
            def chat(text,tools=False):
                chat_id=str(uuid.uuid4())
                response=client.post(f"/api/chats/{chat_id}/turns",json=dict(id=str(uuid.uuid4()),conversation=chat_id,model=model,content=text,workspace_tools=tools))
                self.assertEqual(response.status_code,200,response.text)
            chat("记住周报用中文")
            note=client.get("/api/personal-context").json()["memories"][0]
            self.assertEqual(note["text"],"周报用中文")
            chat("Summarize this week")
            self.assertIn("周报用中文",remote.requests[-1][2]["messages"][-1]["content"])
            client.put("/api/personal-context/settings",json={"enabled":False}).raise_for_status()
            chat("I prefer short answers")
            self.assertEqual(len(client.get("/api/personal-context").json()["memories"]),1)
            self.assertNotIn("周报用中文",remote.requests[-1][2]["messages"][-1]["content"])
            s=client.post("/api/personal-context/skills",json=dict(name="Receipts",trigger="报销,expense report",instructions="Extract VAT and date.")).json()
            chat("帮我整理报销")
            self.assertIn("Extract VAT",remote.requests[-1][2]["messages"][-1]["content"])
            client.put("/api/settings/model-connection",json=dict(source="external",model="example",tools=True,url=f"http://127.0.0.1:{remote.server_port}/v1")).raise_for_status()
            job=client.post("/api/agents",json={"model":model,"task":"/skill Receipts list files for this expense report"}).json()
            completed=wait_for(lambda:(lambda r:r if r["status"]=="completed" else None)(client.get("/api/agents/"+job["id"]).json()))
            self.assertTrue(completed["result"])
            self.assertTrue(any(req.get("tools") and "Extract VAT" in json.dumps(req["messages"])
                                for _,_,req in remote.requests))
            client.put("/api/personal-context/skills/"+s["id"],json={**{k:s[k] for k in ("name","trigger","instructions")},"enabled":False}).raise_for_status()
            chat("/skill Receipts do this")
            self.assertNotIn("Extract VAT",remote.requests[-1][2]["messages"][-1]["content"])
            client.delete("/api/personal-context/memories/"+note["id"]).raise_for_status()
            self.assertEqual(PersonalContext(Store(root)).records(dict(tenant="personal",user="other"),"skill"),[])
            fake.updates=[("31","Hello from bot")]
            response=client.post("/api/bot-channels",json=BOT)
            self.assertEqual(response.status_code,201,response.text)
            channel=response.json()["id"]
            wait_for(lambda: any(v[1]=="fixture answer" for v in fake.messages))
            with app.state.store.db() as db:
                db.execute("UPDATE bot_channels SET poll_after=0")
            wait_for(lambda: any(v["title"]=="Hello from bot" for v in client.get("/api/chats").json()))
            flow=client.post("/api/workflows",json={"name":"Daily notes","nodes":[{"id":"summary","kind":"text","text":"Scheduled output"}]}).json()["id"]
            sched=client.post("/api/schedules",json={"workflow":flow,"interval_seconds":600,"notify_channel":channel})
            self.assertEqual(sched.status_code,201,sched.text)
            with app.state.store.db() as db:
                # Make one occurrence due. Epoch zero aligns the next tick
                # with a wall-clock boundary, potentially seconds from now.
                due=time.time()-1
                db.execute("UPDATE schedules SET due=? WHERE id=?",(due,sched.json()["id"]))
            wait_for(lambda:any("Scheduled output" in v[1] for v in fake.messages))
            result=client.get("/api/runs").json()[0]
            wait_for(lambda:client.get("/api/runs/"+result["id"]).json()["delivery_status"]=="sent")
            self.assertEqual([r[1] for r in fake.messages].count("fixture answer"),1)
            self.assertTrue(all(r[0]=="123" for r in fake.messages))
            # A failed notification retries without rerunning the workflow.
            with app.state.store.db() as db:
                db.execute("UPDATE bot_delivery SET state='failed',attempts=6 WHERE source=?",("run/"+result["id"],))
            retry=client.post("/api/bot-channels/"+channel+"/retry/"+result["id"])
            self.assertEqual(retry.json(),{"retried":1})
            wait_for(lambda:client.get("/api/runs/"+result["id"]).json()["delivery_status"]=="sent")
            self.assertEqual(len(client.get("/api/runs").json()),1)
            with app.state.store.db() as db:
                row=db.execute("SELECT due FROM schedules WHERE id=?",(sched.json()["id"],)).fetchone()
                self.assertEqual(row["due"],due+600)
            self.assertNotIn(BOT["secret"],client.get("/api/bot-channels").text)

    def test_transport_identity_and_paging(self):
        api=BotAPI()
        config,secret=ChannelConfig(**BOT).checked()
        config.update(created=100,id="test")
        def telegram(chat,user,text,ident):
            return dict(update_id=ident,message=dict(chat=chat,**{"from":{"id":user}},text=text,date=110))
        response={"ok":True,"result":[telegram({"type":"group","id":123},123,"group",7),
                     telegram({"type":"private","id":123},456,"stranger",8),telegram({"type":"private","id":123},123,"owner",9)]}
        with patch("mana.platform.bot_channels.request_json",return_value=response):
            self.assertEqual(api.poll(config,secret,{}),([("9","owner")],{"offset":10}))
        config.update(provider="feishu",recipient="oc_test",sender="ou_test",app_id="cli_test")
        def message(sender,msg_id,kind="user"):
            return dict(sender=dict(id=sender,sender_type=kind),chat_id="oc_test",msg_type="text",message_id=msg_id,body=dict(content='{"text":"hi"}'))
        items=[message("ou_test","one"),message("ou_other","two"),message("ou_test","three","app")]
        with patch("mana.platform.bot_channels.request_json",side_effect=[{"code":0,"tenant_access_token":"access"},
                     {"code":0,"data":{"has_more":True,"page_token":"next","items":items}},
                     {"code":0,"data":{"items":[]}},{"code":0}]) as http:
            events,cursor=api.poll(config,"secret",{"start":100,"end":110})
            self.assertEqual(events,[("one","hi")])
            _,cursor=api.poll(config,"secret",cursor)
            self.assertEqual(cursor,{"start":109})
            self.assertIn("page_token=next",http.call_args.args[0])
            api.send(config,"secret","answer","delivery-key")
            self.assertEqual(http.call_args.args[1]["receive_id"],"oc_test")

    def test_restart_failure_retry_and_user_isolation(self):
        with TemporaryDirectory() as tmp:
            store=Store(tmp)
            fake=Provider()
            gateway=Gateway(store,None,fake)
            key=gateway.create(OWNER,ChannelConfig(**BOT))["id"]
            with self.assertRaises(KeyError),store.db() as db:
                gateway.require(dict(tenant="personal",user="else"),key,db)
            with store.db() as db:
                gateway.record_result(db,dict(notify_channel=key,status="failed",id="r1",workflow="Weekly",error="missing file"))
            gateway=Gateway(Store(tmp),None,fake)
            fake.fail=True
            for _ in range(6):
                with store.db() as db:
                    db.execute("UPDATE bot_delivery SET due=0")
                self.assertTrue(gateway.deliver())
            self.assertEqual(gateway.list(OWNER)[0]["failed"],1)
            gateway.toggle(OWNER,key,False)
            self.assertFalse(gateway.deliver())
            gateway.delete(OWNER,key)
            with store.db() as db:
                self.assertEqual(db.execute("SELECT state FROM bot_delivery").fetchone()[0],"cancelled")

