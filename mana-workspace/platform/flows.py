"""A bounded DAG runner with durable runs and periodic triggers."""

from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
import re
import threading
import time


def validate(nodes):
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 64:
        raise ValueError("a workflow requires 1 to 64 nodes")
    graph = {}
    for n in nodes:
        key = n.get("id", "")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", key) or key in graph:
            raise ValueError("invalid or repeated node id")
        if n.get("kind") not in ("text", "search", "chat", "agent", "condition"):
            raise ValueError("unknown node kind")
        deps = n.get("after", [])
        if not isinstance(deps, list) or not all(isinstance(d, str) for d in deps):
            raise ValueError("after must be a list of node ids")
        if not isinstance(n.get("text", ""), str) or len(n.get("text", "")) > 32000:
            raise ValueError("invalid node text")
        graph[key] = n
    done = set()
    while len(done) < len(nodes):
        ready = {
            k
            for k, n in graph.items()
            if k not in done and set(n.get("after", [])) <= done
        }
        if not ready:
            raise ValueError("cyclic graph or unknown predecessor")
        done.update(ready)
    for n in nodes:
        if "when" in n:
            w = n["when"]
            if (
                not isinstance(w, dict)
                or w.get("node") not in n.get("after", [])
                or type(w.get("equals")) is not bool
                or graph[w["node"]]["kind"] != "condition"
            ):
                raise ValueError(
                    "a branch must reference a preceding condition and a boolean outcome"
                )
    return graph


def execute(nodes, operation, stop):
    graph = validate(nodes)
    pending = dict(graph)
    result = {}
    running = {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        while pending or running:
            if stop.is_set():
                raise RuntimeError("service stopping")
            for key, node in list(pending.items()):
                deps = node.get("after", [])
                if not set(deps) <= result.keys():
                    continue
                del pending[key]
                gate = node.get("when")
                if (
                    gate
                    and result[gate["node"]].get("value") is not gate["equals"]
                    or deps
                    and all(result[d]["status"] == "skipped" for d in deps)
                ):
                    result[key] = {"status": "skipped"}
                    continue
                values = [
                    result[d].get("value")
                    for d in deps
                    if result[d]["status"] == "done"
                ]
                running[workers.submit(operation, node, values)] = key
            if running:
                finished, _ = wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    result[running.pop(future)] = {
                        "status": "done",
                        "value": future.result(),
                    }
    return result


class Runner:
    def __init__(self, store, operation, on_finish=None):
        self.on_finish = on_finish
        self.store, self.operation = store, operation
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        with self.store.db() as db:
            for row in db.execute(
                "SELECT tenant,body FROM objects WHERE kind='run' AND json_extract(body,'$.status')='running'"
            ).fetchall():
                run = json.loads(row["body"])
                run.update(status="interrupted", finished=time.time())
                self.store.put(row["tenant"], "run", run, db)
                if self.on_finish:
                    self.on_finish(db, run)
        self.thread = threading.Thread(
            target=self.loop, name="mana-workflows", daemon=True
        )
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()

    def submit(self, principal, workflow, db=None, schedule=None):
        plan = self.store.get(principal["tenant"], "workflow", workflow)
        nodes = plan["nodes"]
        if plan.get("sample_locale"):
            nodes = [dict(n, answer_language=plan["sample_locale"]) if n["kind"] == "chat" else n for n in nodes]
        return self.store.put(
            principal["tenant"],
            "run",
            dict(
                workflow=workflow,
                **({"schedule":schedule["id"], "notify_channel":schedule["notify_channel"], "workflow_name":plan["name"]} if schedule else {}),
                nodes=nodes,
                principal=principal,
                status="queued",
                created=time.time(),
            ),
            db,
        )

    def tick(self):
        now = time.time()
        with self.store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            for s in db.execute(
                "SELECT * FROM schedules WHERE due<=?", (now,)
            ).fetchall():
                self.submit(
                    dict(tenant=s["tenant"], user=s["owner"], admin=False, model=s["model"], scheduled=True),
                    s["workflow"],
                    db, schedule=s,
                )
                db.execute(
                    "UPDATE schedules SET due=? WHERE tenant=? AND id=?",
                    (
                        s["due"]
                        + ((now - s["due"]) // s["interval"] + 1) * s["interval"],
                        s["tenant"],
                        s["id"],
                    ),
                )
            candidate = db.execute(
                "SELECT tenant,body FROM objects WHERE kind='run' AND json_extract(body,'$.status')='queued' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if candidate is None:
                return False
            run = json.loads(candidate["body"])
            run.update(status="running", started=now)
            self.store.put(candidate["tenant"], "run", run, db)
        try:
            run["results"] = execute(
                run["nodes"],
                lambda node, values: self.operation(
                    run["principal"], node, values, self.stop
                ),
                self.stop,
            )
            run["status"] = "done"
        except Exception as exc:
            run.update(status="failed", error=str(exc)[:2000])
        run["finished"] = time.time()
        with self.store.db() as db:
            self.store.put(candidate["tenant"], "run", run, db)
            if self.on_finish:
                self.on_finish(db, run)
        return True

    def loop(self):
        import logging

        while not self.stop.is_set():
            try:
                if self.tick():
                    continue
            except Exception:
                logging.getLogger(__name__).exception("workflow dispatcher error")
            self.stop.wait(1)
