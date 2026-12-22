"""User-controlled preferences and task playbooks shared between conversations."""
import hashlib
import json
import re
import time
import unicodedata


from fastapi import Depends
from pydantic import BaseModel, Field, field_validator


class Note(BaseModel):
    text: str = Field(min_length=1, max_length=512)

    @field_validator("text")
    @classmethod
    def strip_note(cls, value):
        if not value.strip():
            raise ValueError("Enter a memory.")
        return value.strip()


class Skill(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    trigger: str = Field(min_length=1, max_length=240)
    instructions: str = Field(min_length=1, max_length=3200)
    enabled: bool = True

    @field_validator("name", "trigger", "instructions")
    @classmethod
    def strip_field(cls, value):
        if not value.strip():
            raise ValueError("Complete every skill field.")
        return value.strip()


class Preferences(BaseModel):
    enabled: bool


# Learn directly expressed preferences only from the user's own turn.
EXPLICIT = re.compile(r"^(?:(?:please\s+)?remember(?:\s+that)?\b[\s:,-]*|(?:请)?(?:帮我)?记住[：:，,\s]*)", re.I)
PREFERENCE = re.compile(r"^(?:I (?:prefer\b|usually use\b|always want\b)|I['’]d like you to always\b|From now on[, ]|Always (?:use|reply|write|answer)\b|我(?:更?喜欢|偏好|习惯)|(?:今后|以后|默认)(?:都|请|用|使用|回复|把|输出|帮|给)|(?:周报|报告|邮件)(?:默认)?用(?:中文|英文))", re.I)
SECRET = re.compile(r"(?:password|api[_ -]?key|access[_ -]?token|bearer\s|密码|密钥|验证码|sk-[\w-]{10})", re.I)


def fold(value):
    return unicodedata.normalize("NFKC", value).casefold()


def words(text):
    normalized = fold(text)
    tokens = set(re.findall(r"[a-z0-9][a-z0-9_-]+", normalized))
    for run in re.findall(r"[\u3400-\u9fff]+", normalized):
        tokens.update(run[i:i+2] for i in range(max(1, len(run)-1)))
    return tokens - {"to", "the", "it", "in", "for", "and", "my", "of", "please", "帮我", "请帮"}


class PersonalContext:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def scope(p, kind):
        return p["tenant"], kind + ":" + p["user"]

    def enabled(self, p):
        try:
            return self.store.get(*self.scope(p, "memory-option"), "state")["enabled"]
        except KeyError:
            return True

    def records(self, p, kind):
        return self.store.list(*self.scope(p, kind))

    def put(self, p, kind, body, key=None, *, automatic=False, db=None):
        if db is None:
            with self.store.db() as conn:
                conn.execute("BEGIN IMMEDIATE")
                return self.put(p, kind, body, key, automatic=automatic, db=conn)
        tenant, bucket = self.scope(p, kind)
        if key:
            previous = db.execute("SELECT 1 FROM objects WHERE tenant=? AND kind=? AND id=?", (tenant,bucket,key)).fetchone()
            if not previous:
                raise KeyError(kind)
        elif kind == "memory":
            key = hashlib.sha256(fold(body["text"]).encode()).hexdigest()[:32]
        if kind == "skill":
            for row in db.execute("SELECT id,body FROM objects WHERE tenant=? AND kind=?", (tenant,bucket)):
                if row["id"] != key and fold(json.loads(row["body"])["name"]) == fold(body["name"]):
                    raise ValueError("A skill with this name already exists.")
        existing = db.execute("SELECT count(*),count(CASE WHEN id=? THEN 1 END) FROM objects WHERE tenant=? AND kind=?", (key,tenant,bucket)).fetchone()
        if existing[0] >= 100 and not existing[1]:
            if automatic:
                return
            raise ValueError("Remove an entry before adding another (limit 100).")
        record = dict(body, updated=time.time())
        if key:
            record["id"] = key
        return self.store.put(tenant,bucket,record,db)

    def capture(self, p, message, db):
        text = message.strip()
        if not self.enabled(p) or not 2 <= len(text) <= 512 or "\n" in text or SECRET.search(text):
            return
        match = EXPLICIT.match(text)
        note = text[match.end():].strip() if match else text if PREFERENCE.match(text) else ""
        if note:
            self.put(p, "memory", {"text":note}, automatic=True, db=db)

    def context(self, p, task):
        if re.search(r'(?i)\b(?:output|return|respond with|print)\s+(?:only|exactly)\b|只输出|仅返回',task[:400]) and not re.search(r'(?i)\b(?:memory|remember|saved|preference|skill)\b|记忆|偏好|技能',task[:400]):
            return ""
        query = fold(task)
        terms = words(task)
        notes = self.records(p, "memory") if self.enabled(p) else []
        notes.sort(key=lambda n: (len(terms & words(n["text"])), n["updated"]), reverse=True)
        matches = []
        for skill in self.records(p, "skill"):
            if not skill["enabled"]:
                continue
            name = fold(skill["name"])
            selected = re.search(r"(?:^|\s)/skill\s+" + re.escape(name) + r"(?:$|\s|[:：])", query)
            triggers = [fold(v.strip()) for v in re.split("[,;，；\n]",skill["trigger"]) if v.strip()]
            score = max((len(words(t) & terms)/max(1,len(words(t))) for t in triggers),default=0)
            if selected or name in query or any(t in query for t in triggers) or score >= 0.6:
                matches.append((bool(selected), name in query, score, skill["name"], skill["instructions"]))
        tips = [{"name":name,"steps":instructions} for _,_,_,name,instructions in sorted(matches,reverse=True)[:2]]
        if not notes and not tips:
            return ""
        return ("User-saved context. Apply relevant preferences and playbooks to the current request within existing tool permissions.\n"
                + json.dumps({"preferences":[n["text"] for n in notes[:6]],"skills":tips}, ensure_ascii=False))

    def routes(self, app, who):
        @app.get("/api/personal-context")
        def index(p=Depends(who)):
            return dict(enabled=self.enabled(p), memories=self.records(p,"memory"), skills=self.records(p,"skill"))

        @app.put("/api/personal-context/settings")
        def settings(body: Preferences, p=Depends(who)):
            return self.store.put(*self.scope(p,"memory-option"),dict(id="state",enabled=body.enabled))

        @app.post("/api/personal-context/memories", status_code=201)
        def add_note(body: Note, p=Depends(who)):
            return self.put(p,"memory",body.model_dump())

        @app.put("/api/personal-context/memories/{key}")
        def edit_note(key: str, body: Note, p=Depends(who)):
            return self.put(p,"memory",body.model_dump(),key)

        @app.post("/api/personal-context/skills", status_code=201)
        def add_skill(body: Skill, p=Depends(who)):
            return self.put(p,"skill",body.model_dump())

        @app.put("/api/personal-context/skills/{key}")
        def edit_skill(key: str, body: Skill, p=Depends(who)):
            return self.put(p,"skill",body.model_dump(),key)

        @app.delete("/api/personal-context/{collection}/{key}")
        def remove(collection: str, key: str, p=Depends(who)):
            kind = {"memories":"memory","skills":"skill"}[collection]
            with self.store.db() as db:
                if not db.execute("DELETE FROM objects WHERE tenant=? AND kind=? AND id=?",(*self.scope(p,kind),key)).rowcount:
                    raise KeyError(kind)
            return {"deleted":True}

