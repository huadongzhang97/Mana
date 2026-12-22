"""Durable tenant-scoped workspaces, request history and usage receipts."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
import uuid


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "platform.sqlite3"
        with self.db() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS objects(
                    tenant TEXT, kind TEXT, id TEXT, body TEXT NOT NULL,
                    PRIMARY KEY(tenant,kind,id));
                CREATE TABLE IF NOT EXISTS chunks(
                    tenant TEXT, kb TEXT, file TEXT, unit INTEGER, offset INTEGER,
                    text TEXT, vector BLOB, PRIMARY KEY(tenant,kb,file,unit,offset));
                CREATE TABLE IF NOT EXISTS events(
                    id INTEGER PRIMARY KEY, ts REAL, tenant TEXT, user TEXT, method TEXT,
                    path TEXT, status INTEGER, ms REAL, request TEXT, response TEXT);
                CREATE INDEX IF NOT EXISTS events_tenant ON events(tenant,id);
                CREATE INDEX IF NOT EXISTS successful_kb_queries ON events(tenant,user,path,id)
                    WHERE method='POST' AND status=200 AND path GLOB '/api/knowledge/*';
                CREATE TABLE IF NOT EXISTS usage(
                    ts REAL, tenant TEXT, user TEXT, app TEXT, provider TEXT, model TEXT,
                    input INTEGER, output INTEGER, cost REAL);
                CREATE TABLE IF NOT EXISTS schedules(
                    tenant TEXT, id TEXT, owner TEXT, workflow TEXT, interval INTEGER,
                    due REAL, PRIMARY KEY(tenant,id));
            """)
            from .message_gateway import install_schema
            install_schema(db)
            db.execute("BEGIN IMMEDIATE")
            if "model" not in {row["name"] for row in db.execute("PRAGMA table_info(schedules)")}:
                db.execute("ALTER TABLE schedules ADD COLUMN model TEXT")
            if "notify_channel" not in {r["name"] for r in db.execute("PRAGMA table_info(schedules)")}:
                db.execute("ALTER TABLE schedules ADD COLUMN notify_channel TEXT")

    @contextmanager
    def db(self):
        connection = sqlite3.connect(self.path, timeout=15)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def list(self, tenant, kind):
        with self.db() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT body FROM objects WHERE tenant=? AND kind=? ORDER BY rowid DESC",
                    (tenant, kind),
                )
            ]

    def get(self, tenant, kind, key):
        with self.db() as db:
            row = db.execute(
                "SELECT body FROM objects WHERE tenant=? AND kind=? AND id=?",
                (tenant, kind, key),
            ).fetchone()
        if row is None:
            raise KeyError(kind)
        return json.loads(row[0])

    def put(self, tenant, kind, record, db=None):
        if db is None:
            with self.db() as conn:
                return self.put(tenant, kind, record, conn)
        record = dict(record)
        record.setdefault("id", uuid.uuid4().hex)
        db.execute(
            "INSERT OR REPLACE INTO objects VALUES(?,?,?,?)",
            (tenant, kind, record["id"], json.dumps(record, ensure_ascii=False)),
        )
        return record

    def charge(self, principal, app, provider, model, usage, prices):
        inp, out = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
        price = prices.get(provider + "/" + model)
        cost = (inp * price[0] + out * price[1]) / 1e6 if price is not None else None
        with self.db() as db:
            db.execute(
                "INSERT INTO usage VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    time.time(),
                    principal["tenant"],
                    principal["user"],
                    app,
                    provider,
                    model,
                    inp,
                    out,
                    cost,
                ),
            )

    def knowledge_history(self, principal, books, before, limit):
        paths = [f"/api/knowledge/{book}/{action}" for book in books for action in ("answer", "search")]
        params = [principal["tenant"], principal["user"], *paths]
        query = (
            "SELECT id,ts,path,request,response FROM events WHERE tenant=? AND user=? "
            "AND method='POST' AND status=200 AND path GLOB '/api/knowledge/*' "
            f"AND path IN ({','.join('?' for _ in paths)}) AND json_valid(request) AND json_valid(response)"
        )
        if before is not None:
            query += " AND id<?"
            params.append(before)
        with self.db() as db:
            rows = db.execute(query + " ORDER BY id DESC LIMIT ?", [*params, limit+1]).fetchall()
        items = []
        for row in rows[:limit]:
            result = json.loads(row["response"])
            kind = row["path"].rsplit("/", 1)[1]
            entry = dict(id=row["id"], created=row["ts"], kind=kind, query=json.loads(row["request"])["query"])
            if kind == "answer":
                entry.update(answer=result["answer"], model=result["model"], sources=result["sources"])
            else:
                entry["sources"] = result
            items.append(entry)
        return dict(items=items, next_before=items[-1]["id"] if len(rows)>limit else None)

    def metrics(self, tenant, since):
        with self.db() as db:
            usage = db.execute(
                """SELECT user,app,provider,model, count(*) calls, sum(input) input,
                sum(output) output, sum(cost) known_cost, count(*)-count(cost) unpriced
                FROM usage WHERE tenant=? AND ts>=? GROUP BY user,app,provider,model""",
                (tenant, since),
            )
            events = db.execute(
                """SELECT strftime('%Y-%m-%dT%H',ts,'unixepoch') hour,
                method, path, count(*) calls, sum(status>=400) errors, avg(ms) mean_ms
                FROM events WHERE tenant=? AND ts>=? GROUP BY hour,method,path ORDER BY hour""",
                (tenant, since),
            )
            hours = db.execute(
                """SELECT strftime('%Y-%m-%dT%H',ts,'unixepoch') hour, user,app,provider,model,
                sum(input+output) tokens,sum(cost) known_cost FROM usage WHERE tenant=? AND ts>=?
                GROUP BY hour,user,app,provider,model ORDER BY hour""",
                (tenant, since),
            )
            return dict(
                usage=[dict(x) for x in usage],
                activity=[dict(x) for x in events],
                usage_by_hour=[dict(x) for x in hours],
            )
