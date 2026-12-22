"""Durable bot inbox and delivery queue, isolated by channel and workspace owner."""
import hashlib
import json
import logging
import threading
import time
import uuid

from fastapi import Depends
from pydantic import BaseModel

from mana.agent.credentials import CredentialStore
from .bot_channels import BotAPI, ChannelConfig


class Toggle(BaseModel):
    enabled: bool


def install_schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS bot_channels(
            id TEXT PRIMARY KEY,tenant TEXT NOT NULL,owner TEXT NOT NULL,config TEXT NOT NULL,
            identity TEXT UNIQUE NOT NULL,enabled INTEGER NOT NULL,cursor TEXT NOT NULL,
            poll_after REAL NOT NULL DEFAULT 0,error TEXT NOT NULL DEFAULT '');
        CREATE TABLE IF NOT EXISTS bot_inbox(
            channel TEXT NOT NULL,event TEXT NOT NULL,text TEXT NOT NULL,state TEXT NOT NULL DEFAULT 'pending',
            due REAL NOT NULL DEFAULT 0, PRIMARY KEY(channel,event));
        CREATE TABLE IF NOT EXISTS bot_delivery(
            channel TEXT NOT NULL,source TEXT NOT NULL,part INTEGER NOT NULL,body TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
            due REAL NOT NULL DEFAULT 0,error TEXT NOT NULL DEFAULT '',
            PRIMARY KEY(channel,source,part));
    """)


class Gateway:
    def __init__(self, store, respond, transport=None, accounts=None):
        self.accounts = accounts
        self.active = threading.Event()
        self.store, self.respond = store, respond
        self.transport = transport or BotAPI()
        self.secrets = CredentialStore(store.root/"studio"/"agents"/".bot-credentials")
        self.stop = threading.Event()
        self.threads = []
        self.lock = threading.RLock()

    def create(self, p, body):
        config, secret = body.checked()
        key = uuid.uuid4().hex
        bot = secret.partition(":")[0] if body.provider=="telegram" else body.app_id+"/"+body.recipient
        identity = hashlib.sha256((body.provider+"/"+bot).encode()).hexdigest()
        config.update(id=key, created=time.time())
        spec={"url":"mana:bot/"+key}
        with self.lock, self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM bot_channels WHERE identity=?", (identity,)).fetchone():
                raise ValueError("This bot connection already exists.")
            self.secrets.write(spec, {"token":secret})
            try:
                db.execute("INSERT INTO bot_channels(id,tenant,owner,config,identity,enabled,cursor) VALUES(?,?,?,?,?,1,'{}')",
                           (key,p["tenant"],p["user"],json.dumps(config),identity))
                db.commit()
            except Exception:
                self.secrets.delete(spec)
                raise
        self.active.set()
        return config

    def list(self, p):
        with self.store.db() as db:
            return [dict(json.loads(row["config"]),enabled=bool(row["enabled"]),error=row["error"],failed=row["failed"])
                    for row in db.execute("""SELECT c.*, (SELECT count(*) FROM bot_delivery WHERE channel=c.id AND state='failed') AS failed
                        FROM bot_channels c WHERE tenant=? AND owner=? ORDER BY c.rowid""",
                                          (p["tenant"],p["user"]))]

    def require(self, p, key, db):
        row=db.execute("SELECT * FROM bot_channels WHERE id=? AND tenant=? AND owner=?",
                       (key,p["tenant"],p["user"])).fetchone()
        if row is None:
            raise KeyError("channel")
        return row

    def refresh_active(self):
        with self.store.db() as db:
            enabled=db.execute("SELECT 1 FROM bot_channels WHERE enabled LIMIT 1").fetchone()
        if enabled:
            self.active.set()
        else:
            self.active.clear()

    def toggle(self, p, key, enabled):
        with self.lock, self.store.db() as db:
            self.require(p,key,db)
            db.execute("UPDATE bot_channels SET enabled=?,poll_after=0,error='' WHERE id=?", (enabled,key))
            db.commit()
            self.refresh_active()

    def delete(self, p, key):
        with self.lock, self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            self.require(p,key,db)
            db.execute("DELETE FROM bot_channels WHERE id=?", (key,))
            db.execute("DELETE FROM bot_inbox WHERE channel=?", (key,))
            db.execute("UPDATE bot_delivery SET state='cancelled',body='' WHERE channel=? AND state IN ('queued','failed')",(key,))
            db.commit()
            self.secrets.delete({"url":"mana:bot/"+key})
            self.refresh_active()
            if isinstance(self.transport,BotAPI):
                self.transport.tokens.pop(key,None)

    def token(self, key):
        value=self.secrets.read({"url":"mana:bot/"+key})
        if not value:
            raise ValueError("Bot credential is missing.")
        return value["token"]

    def poll(self):
        with self.store.db() as db:
            rows=db.execute("SELECT * FROM bot_channels WHERE enabled AND poll_after<=? ORDER BY poll_after LIMIT 8",(time.time(),)).fetchall()
        for row in rows:
            if self.stop.is_set():
                break
            key=row["id"]
            try:
                config=json.loads(row["config"])
                events,cursor=self.transport.poll(config,self.token(key),json.loads(row["cursor"]))
                with self.store.db() as db:
                    db.execute("BEGIN IMMEDIATE")
                    if not db.execute("UPDATE bot_channels SET cursor=?,poll_after=?,error='' WHERE id=? AND enabled",
                                      (json.dumps(cursor),time.time()+6,key)).rowcount:
                        continue
                    for event, text in events:
                        db.execute("INSERT OR IGNORE INTO bot_inbox(channel,event,text) VALUES(?,?,?)",(key,event,text))
            except Exception as exc:
                with self.store.db() as db:
                    db.execute("UPDATE bot_channels SET error=?,poll_after=? WHERE id=?",
                               (self.failure(exc),time.time()+30,key))
        return bool(rows)

    @staticmethod
    def failure(exc):
        # Transport and model exceptions can carry provider credentials or prompts.
        if isinstance(exc,ValueError) and str(exc).startswith(("Bot authentication failed","Bot provider returned HTTP ","Cannot read bot conversation (provider code ","Cannot send bot message (provider code ")):
            return str(exc)[:120]
        return "Channel request failed. Check the bot credentials, access and network."

    @staticmethod
    def enqueue(db, channel, source, body):
        # Unicode code points may occupy two Telegram UTF-16 units.
        for part,start in enumerate(range(0,len(body),1900)):
            db.execute("INSERT OR IGNORE INTO bot_delivery(channel,source,part,body) VALUES(?,?,?,?)",
                       (channel,source,part,body[start:start+1900]))

    def inbox(self):
        with self.store.db() as db:
            row=db.execute("""SELECT c.*,i.text,i.event FROM bot_inbox i JOIN bot_channels c ON c.id=i.channel
                WHERE c.enabled AND i.state='pending' AND i.due<=? AND NOT EXISTS(
                SELECT 1 FROM bot_inbox older WHERE older.channel=i.channel AND older.state='pending' AND older.rowid<i.rowid)
                ORDER BY i.rowid LIMIT 1""",(time.time(),)).fetchone()
        if not row:
            return False
        channel=json.loads(row["config"])
        source="reply/"+row["event"]
        try:
            reply=self.respond(dict(tenant=row["tenant"],user=row["owner"],admin=False,channel=True),
                               channel,row["event"],row["text"])
        except Exception:
            reply=("Mana 未能完成请求。请在工作台检查模型和渠道状态。"
                   if any("\u3400" <= char <= "\u9fff" for char in row["text"])
                   else "Mana could not complete this request. Check the model and channel status in the workspace.")
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM bot_channels WHERE id=? AND enabled",(row["id"],)).fetchone():
                return False
            if reply is None:
                db.execute("UPDATE bot_inbox SET due=? WHERE channel=? AND event=?",(time.time()+2,row["id"],row["event"]))
            else:
                self.enqueue(db,row["id"],source,reply)
                db.execute("UPDATE bot_inbox SET state='done',text='' WHERE channel=? AND event=?",(row["id"],row["event"]))
        return True

    def deliver(self):
        with self.store.db() as db:
            row=db.execute("""SELECT d.*,c.config FROM bot_delivery d JOIN bot_channels c ON c.id=d.channel
                WHERE c.enabled AND d.state='queued' AND d.due<=? AND NOT EXISTS(
                SELECT 1 FROM bot_delivery part WHERE part.channel=d.channel AND part.source=d.source
                AND part.part<d.part AND part.state!='sent') ORDER BY d.rowid LIMIT 1""",(time.time(),)).fetchone()
        if not row:
            return False
        ident=(row["channel"],row["source"],row["part"])
        with self.lock:
            with self.store.db() as db:
                if not db.execute("SELECT 1 FROM bot_channels WHERE id=? AND enabled", (ident[0],)).fetchone():
                    return False
            try:
                self.transport.send(json.loads(row["config"]),self.token(ident[0]),row["body"],"/".join(map(str,ident)))
                state,error="sent",""
            except Exception as exc:
                state="failed" if row["attempts"]>=5 else "queued"
                error=self.failure(exc)
            with self.store.db() as db:
                db.execute("""UPDATE bot_delivery SET state=?,error=?,attempts=attempts+1,due=?
                    WHERE channel=? AND source=? AND part=?""",(state,error,time.time()+min(300,5*2**row["attempts"]),*ident))
        return True

    def record_result(self, db, run):
        channel=run.get("notify_channel")
        if not channel:
            return
        heading=f'{run.get("workflow_name",run["workflow"])} · {run["status"]}'
        lines=[heading]
        if run.get("error"):
            lines.append(run["error"])
        for node,step in run.get("results",{}).items():
            if step.get("status")=="done":
                value=step.get("value")
                lines.append(f'{node}: '+(value if isinstance(value,str) else json.dumps(value,ensure_ascii=False)))
        text="\n\n".join(lines)
        if len(text)>12000:
            text=text[:11900]+"\n… Open the run in Mana for the full output."
        self.enqueue(db,channel,"run/"+run["id"],text)
        db.execute("""UPDATE bot_delivery SET state='cancelled',body='' WHERE channel=? AND source=? AND NOT EXISTS(
            SELECT 1 FROM bot_channels WHERE id=?)""",(channel,"run/"+run["id"],channel))

    def start(self):
        self.stop.clear()
        if self.accounts is not None:
            with self.store.db() as db:
                for row in db.execute("SELECT id,tenant,owner FROM bot_channels WHERE enabled").fetchall():
                    account=self.accounts.get(row["owner"],{})
                    if account.get("tenant")!=row["tenant"] or not account.get("admin"):
                        db.execute("UPDATE bot_channels SET enabled=0 WHERE id=?", (row["id"],))
        self.refresh_active()
        for operation in (self.poll,self.inbox,self.deliver):
            thread=threading.Thread(target=self.loop,args=(operation,),name="mana-bot-"+operation.__name__,daemon=True)
            thread.start()
            self.threads.append(thread)

    def loop(self, operation):
        while not self.stop.is_set():
            self.active.wait()
            if self.stop.is_set():
                break
            try:
                active=operation()
            except Exception:
                logging.getLogger(__name__).warning("Bot dispatcher operation failed: %s",operation.__name__)
                active=False
            self.stop.wait(.1 if active else 1.5)

    def close(self):
        self.stop.set()
        self.active.set()
        for thread in self.threads:
            thread.join()
        self.threads.clear()

    def statuses(self, p, records):
        wanted = {r["id"]:r for r in records if r.get("notify_channel") and r["principal"]["user"]==p["user"]}
        if not wanted:
            return records
        with self.store.db() as db:
            for key,record in wanted.items():
                states = {r["state"] for r in db.execute("SELECT state FROM bot_delivery WHERE channel=? AND source=?",
                                                         (record["notify_channel"],"run/"+key))}
                record["delivery_status"] = next((s for s in ("failed","cancelled","queued","sent") if s in states), "pending")
        return records

    def routes(self, app, who, admin):
        @app.get("/api/bot-channels")
        def listing(p=Depends(who)):
            return self.list(p)

        @app.post("/api/bot-channels",status_code=201)
        def create(body:ChannelConfig,p=Depends(admin)):
            return self.create(p,body)

        @app.put("/api/bot-channels/{key}")
        def toggle(key:str,body:Toggle,p=Depends(admin)):
            self.toggle(p,key,body.enabled)
            return {"enabled":body.enabled}

        @app.delete("/api/bot-channels/{key}")
        def remove(key:str,p=Depends(admin)):
            self.delete(p,key)
            return {"deleted":True}

        @app.post("/api/bot-channels/{key}/retry")
        def retry_failed(key:str,p=Depends(who)):
            with self.store.db() as db:
                self.require(p,key,db)
                count=db.execute("UPDATE bot_delivery SET state='queued',attempts=0,due=0,error='' WHERE channel=? AND state='failed'",(key,)).rowcount
            return {"retried":count}

        @app.post("/api/bot-channels/{key}/retry/{run}")
        def retry(key:str,run:uuid.UUID,p=Depends(who)):
            with self.store.db() as db:
                self.require(p,key,db)
                updated=db.execute("""UPDATE bot_delivery SET state='queued',attempts=0,due=0,error=''
                    WHERE channel=? AND source=? AND state='failed'""",(key,"run/"+run.hex)).rowcount
            return {"retried":updated}

