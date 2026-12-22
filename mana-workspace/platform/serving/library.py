"""Model-library operations restricted to the workspace's configured local roots."""
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

from mana_engine.api import download
from .auxiliary import DRAFTS
from .catalog import target_gguf, weight_folder

from mana.layout import PACKAGE_ROOT

CATALOG = json.loads((PACKAGE_ROOT / "data/model-downloads.json").read_text("utf-8"))
for item in CATALOG:
    draft = DRAFTS.get(item["model"])
    if draft and draft[0] == "DSpark":
        item["draft"] = {"kind": draft[0], "size": sum(f[1] for f in draft[3])}
        # The advertised weight sizes refer to the same snapshot as the draft.
        if "weight_bytes" in item and item["repo"] == draft[1]:
            item["revision"] = draft[2]
METADATA = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "tokenizer.model", "merges.txt", "vocab.json",
            "model.safetensors.index.json", "chat_template.jinja", "preprocessor_config.json",
            "original-config.json", "added_tokens.json", "params.json"}


def safe_file(name):
    return bool(re.fullmatch(r"[\w.-]+", name)) and name not in (".", "..") and not Path(name).is_reserved()


def plain(path):
    return not path.is_symlink() and not (path.exists() and
        getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def manifest(item, info):
    revision = info.get("sha", "")
    if not re.fullmatch("[a-f0-9]{40}", revision) or item.get("revision", revision) != revision:
        raise ValueError("Missing repository revision.")
    selector = item["selector"]
    files, shards = [], {}
    for entry in info["siblings"]:
        name = entry["rfilename"]
        parts = name.split("/")
        leaf = parts[-1]
        if any(not safe_file(p) for p in parts):
            continue
        meta = len(parts) == 1 and leaf in METADATA
        if item["format"] == "safetensors":
            weight = len(parts) == 1 and leaf.endswith(".safetensors")
        elif ".SHARDS." in selector:
            weight = bool(re.fullmatch(re.escape(selector).replace(r"\.SHARDS\.", r"-\d{5}-of-\d{5}\."), name))
        else:
            weight = leaf.lower().endswith(".gguf") and (name == selector or parts[:-1] == [selector])
        if not (weight or meta):
            continue
        if weight:
            match = re.search(r"-(\d{5})-of-(\d{5})\.", leaf)
            if match:
                total = int(match[2])
                shards.setdefault((leaf[:match.start()],total),set()).add(int(match[1]))
        size = entry.get("size")
        if not isinstance(size, int) or size < 0:
            raise ValueError("Missing size for " + leaf)
        files.append((name, leaf, size, (entry.get("lfs") or {}).get("sha256")))
    if not any(f[1].endswith((".gguf", ".safetensors")) for f in files):
        raise ValueError("No matching weights in this revision.")
    indexed = item["format"]=="safetensors" and any(f[1]=="model.safetensors.index.json" for f in files)
    for (_,n),indices in shards.items():
        # Indexed releases can retain an old shard count after repacking. Verify their
        # authoritative tensor-to-file map before fetching the first weight file.
        if indexed or indices == set(range(1,n+1)):
            continue
        raise ValueError("Incomplete weight shards in this revision.")
    files.sort(key=lambda f: f[1]!="model.safetensors.index.json")
    if len({f[1].lower() for f in files}) != len(files):
        raise ValueError("Duplicate filenames in this revision.")
    if "weight_bytes" in item:
        weights = [f for f in files if f[1].endswith(".gguf")]
        if sum(f[2] for f in weights) != item["weight_bytes"] or any(
                not re.fullmatch("[a-f0-9]{64}", f[3] or "") for f in weights):
            raise ValueError("Unexpected weight size or missing checksum in the selected revision.")
    return revision, files


class ModelLibrary:
    def __init__(self, manager):
        self.manager = manager
        self.job = {}
        self.lock = threading.RLock()
        self.waiting = deque()
        self.recent = deque(maxlen=12)
        self.running = False

    def status(self):
        with self.lock:
            active = [self.job] if self.job.get("state") in ("preparing", "downloading") else []
            jobs = [dict(j) for j in (*active, *self.waiting, *self.recent)]
            return {**self.job, "jobs": jobs}

    def update(self, **values):
        with self.lock:
            self.job.update(values)
            if values.get("state") in ("completed", "failed"):
                self.recent.appendleft(dict(self.job))

    def _target(self, root, label):
        if root not in {Path(p).resolve() for p in self.manager.roots} or not root.is_dir() or weight_folder(root):
            raise ValueError("Choose a configured library folder, separate from an individual model.")
        target = root / label
        suffix = 1
        while target.exists():
            if weight_folder(target):
                raise ValueError("This model folder already contains weights.")
            suffix += 1
            target = root / (label+"-"+str(suffix))
        return target

    def start(self, ident, destination):
        item = next((r for r in CATALOG if r["id"] == ident), None)
        if not item or not destination:
            raise ValueError("Select a model and a model folder.")
        root = Path(destination).resolve(strict=True)
        with self.manager.lock, self.lock:
            label = item["model"]+"-"+re.sub(r"[^A-Za-z0-9._-]+", "-", item["variant"])
            for job in (self.job, *self.waiting):
                if (job.get("state") in ("preparing", "downloading", "queued")
                        and job["id"] == ident and Path(job["root"]) == root):
                    return {**job, "jobs": self.status()["jobs"]}
            self._target(root, label)
            job = dict(task_id=uuid.uuid4().hex, id=ident, name=label, model=item["model"],
                       variant=item["variant"], state="queued", done=0, total=0, root=str(root))
            return self._enqueue(job)

    def _enqueue(self, job):
        if self.running:
            self.waiting.append(job)
        else:
            self.job = job
            job["state"] = "preparing"
            self.running = True
            try:
                threading.Thread(target=self._drain, name="model-downloads", daemon=True).start()
            except RuntimeError:
                self.running = False
                self.update(state="failed", error="Could not start the download worker.")
                raise
        return {**job, "jobs": self.status()["jobs"]}

    def pending_local(self):
        with self.lock:
            return any(j.get("kind") and j["state"] in ("queued", "preparing", "downloading")
                       for j in (self.job, *self.waiting))

    def _installed(self, ident):
        row = next((m for m in self.manager.models if m["id"] == ident), None)
        if not row:
            raise ValueError("Refresh the model library.")
        folder = Path(row["path"]).resolve(strict=True)
        if not any(folder.is_relative_to(Path(root).resolve()) for root in self.manager.roots):
            raise ValueError("Model is outside configured folders.")
        return row

    def _destination(self, destination, *parts):
        root = Path(destination).resolve(strict=True)
        if root not in {Path(p).resolve() for p in self.manager.roots} or not root.is_dir():
            raise ValueError("Choose a configured model folder.")
        path = root
        for part in parts:
            if not safe_file(part):
                raise ValueError("Invalid model subfolder.")
            path = path / part
            if not plain(path) or path.resolve().parent != path.parent:
                raise ValueError("Unsafe cache destination.")
        return path

    def preview(self, ident):
        from mana_engine.api import preparation_plan
        from .auxiliary import checkpoint
        with self.manager.lock:
            row = self._installed(ident)
            if not row.get("prepare_kind") or row.get("prepared"):
                raise ValueError("This model does not need preparation.")
            key = checkpoint(row["name"])
            refs = [dict(id=m["id"], name=m["name"]) for m in self.manager.models
                    if m["family"] == "qwen" and m["format"] == "gguf" and
                    (not key or checkpoint(m["name"]) == key)]
            refs.sort(key=lambda item: "Q4_K_XL" not in item["name"])
            seen = set()
            for ref in refs:
                if ref["name"] in seen or sum(r["name"] == ref["name"] for r in refs) > 1:
                    seen.add(ref["name"])
                    ref["name"] += " · " + self._installed(ref["id"])["path"]
            destinations = []
            for root in self.manager.roots:
                if not Path(root).is_dir():
                    continue
                if weight_folder(Path(root)):
                    continue
                output = self._destination(root, ".mana-engine-prepared", "model-" + ident)
                plan = preparation_plan(row["path"], output)
                if plan["ready"]:
                    raise ValueError("Already prepared. Refresh the model library.")
                destinations.append(dict(plan, root=root))
            if not destinations:
                raise ValueError("Add a library folder outside the individual model directory.")
            return dict(references=refs, destinations=destinations)

    def start_local(self, kind, ident, root, reference=None):
        with self.manager.lock, self.lock:
            entry = self._installed(ident)
            if self.manager.installation["state"] == "running":
                raise ValueError("Dependency installation is in progress.")
            self._destination(root)
            if kind == "prepare":
                preview = self.preview(ident)
                plan = next((p for p in preview["destinations"] if p["root"] == root), None)
                if not plan or plan["free"] < plan["reserve"]:
                    raise ValueError("Not enough free disk space.")
                if plan["kind"].startswith("qwen") and reference not in [m["id"] for m in preview["references"]]:
                    raise ValueError("Select a matching local GGUF reference.")
                label, key, total = "Prepare", ident, 0
            elif kind == "auxiliary":
                aux = entry.get("auxiliary") or {}
                key = aux.get("model")
                if key not in DRAFTS or aux["state"] in ("ready", "pending"):
                    raise ValueError("No additional download is needed.")
                label, total = aux["kind"], aux["size"]
            else:
                raise ValueError("Unknown library action.")
            for task in (self.job, *self.waiting):
                if task.get("kind") == kind and task["key"] == key and task["state"] in ("queued", "preparing", "downloading"):
                    return self.status()
            job = dict(task_id=uuid.uuid4().hex, kind=kind, key=key, id=ident,
                       name=entry["name"], model=entry["name"], variant=label, reference=reference,
                       root=root, state="queued", done=0, total=total)
            return self._enqueue(job)

    def _prepare(self, job):
        from mana_engine.api import prepare_model
        with self.manager.lock:
            entry = self._installed(job["id"])
            preview = self.preview(job["id"])
            plan = next(p for p in preview["destinations"] if p["root"] == job["root"])
            reference = None
            if plan["kind"].startswith("qwen"):
                if job["reference"] not in [item["id"] for item in preview["references"]]:
                    raise ValueError("GGUF reference changed. Refresh the model library.")
                reference = self._installed(job["reference"])["path"]
        def progress(stage, done, total):
            self.update(stage=stage, done=done, total=total)
        options = {}
        if plan["kind"] == "deepseek-native" and not os.environ.get("MANA_ENGINE_CONVERTER_PYTHON"):
            from mana.layout import RUNTIME_ROOT
            # Older local installs can reuse their dedicated conversion environment.
            local = RUNTIME_ROOT / "build" / "external-deepseek" / (
                "converter-win/Scripts/python.exe" if os.name == "nt" else "converter-linux/bin/python")
            if local.is_file():
                options["python"] = str(local)
        prepare_model(entry["path"], output=plan["output"], reference=reference, progress=progress, **options)
        self.manager.refresh()
        self.update(state="completed", stage="ready", done=1, total=1)

    def _auxiliary(self, job):
        with self.manager.lock:
            entry = self._installed(job["id"])
        key = job["key"]
        if (entry.get("auxiliary") or {}).get("model") != key:
            raise ValueError("Model changed. Refresh the library.")
        kind, repo, revision, files = DRAFTS[key]
        target = self._destination(job["root"], ".drafts", key, kind)
        stage = self._destination(job["root"], ".drafts", key, ".partial-" + kind)
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            raise ValueError("Draft folder already exists. Check its files before retrying.")
        stage.mkdir(parents=True, exist_ok=True)
        allowed = {Path(name).name + suffix for name, _, _ in files
                   for suffix in ("", ".part", ".verified.json", ".verified.json.tmp")}
        if any(p.name not in allowed or not plain(p) or not p.is_file() or p.stat().st_nlink != 1
               for p in stage.iterdir()):
            raise ValueError("Unexpected file in the draft staging folder.")
        if shutil.disk_usage(stage).free < job["total"] - sum(p.stat().st_size for p in stage.iterdir()):
            raise ValueError("Not enough free disk space.")
        done = 0
        for name, size, digest in files:
            path = stage / Path(name).name
            self.update(state="downloading", file=path.name, done=done)
            download(f"https://huggingface.co/{repo}/resolve/{revision}/{name}", path,
                     size=size, sha256=digest, progress=lambda n: self.update(done=done+n))
            done += size
        with self.manager.lock:
            self._destination(job["root"], ".drafts", key, kind)
            if target.is_dir():
                target.rmdir()  # Only an empty directory, never an existing draft.
            stage.rename(target)
            rows = self.manager.refresh()
            row = next((m for m in rows if m["id"] == job["id"]), {})
            if (row.get("auxiliary") or {}).get("state") not in ("ready", "pending"):
                raise ValueError("Downloaded draft could not be matched to this model.")
        self.update(state="completed", done=done)

    def cancel_waiting(self, task_id):
        with self.lock:
            for job in self.waiting:
                if job["task_id"] == task_id:
                    self.waiting.remove(job)
                    return self.status()
            raise ValueError("Only waiting downloads can be removed.")

    def _drain(self):
        while True:
            job = self.job
            try:
                if job.get("kind") == "prepare":
                    self._prepare(job)
                elif job.get("kind") == "auxiliary":
                    self._auxiliary(job)
                else:
                    item = next(row for row in CATALOG if row["id"] == job["id"])
                    root = Path(job["root"])
                    with self.manager.lock:
                        target = self._target(root, job["name"])
                    self._fetch(item, root, target)
            except Exception as exc:
                self.update(state="failed", error=str(exc))
            with self.lock:
                if not self.waiting:
                    self.running = False
                    return
                self.job = self.waiting.popleft()
                self.job["state"] = "preparing"

    def _fetch(self, item, root, target):
        try:
            base = "https://huggingface.co/"
            snapshot = "/revision/" + item["revision"] if item.get("revision") else ""
            req = Request(base+"api/models/"+item["repo"]+snapshot+"?blobs=true",headers={"User-Agent":"Mana"})
            with urlopen(req, timeout=30) as response:
                revision, files = manifest(item, json.load(response))
            stage = root / (".mana-download-"+item["id"]+"-"+revision)
            stage.mkdir(exist_ok=True)
            if not plain(stage) or stage.resolve().parent != root:
                raise ValueError("Invalid download staging folder.")
            expected = {leaf+s for _,leaf,_,_ in files for s in ("", ".part", ".verified.json")}
            if any(p.name not in expected or not plain(p) or not p.is_file() or p.stat().st_nlink > 1 for p in stage.iterdir()):
                raise ValueError("Unexpected files in download staging folder.")
            total = sum(f[2] for f in files)
            allocated = sum(p.stat().st_size for p in stage.iterdir() if not p.name.endswith(".verified.json"))
            if shutil.disk_usage(root).free < total-allocated:
                raise ValueError("Not enough free disk space.")
            self.update(state="downloading",total=total,revision=revision)
            done = 0
            for remote,leaf,size,checksum in files:
                self.update(file=leaf,done=done)
                download(base+item["repo"]+"/resolve/"+revision+"/"+quote(remote,safe="/"),stage/leaf,
                         size=size,sha256=checksum,progress=lambda n:self.update(done=done+n))
                if leaf == "model.safetensors.index.json":
                    weights = json.loads((stage/leaf).read_text("utf-8"))["weight_map"]
                    published = {f[1] for f in files if f[1].endswith(".safetensors")}
                    if not weights or not set(weights.values()).issubset(published):
                        raise ValueError("The weight index references unavailable shards.")
                done += size
            with self.manager.lock:
                if root not in {Path(p).resolve() for p in self.manager.roots} or target.exists():
                    raise ValueError("The destination changed during the download.")
                stage.rename(target)
                self.manager.refresh()
            self.update(state="completed",done=total)
        except Exception as exc:
            self.update(state="failed",error=str(exc))

    def remove(self, ident, confirmation=None):
        with self.manager.lock:
            entry = next((m for m in self.manager.models if m["id"] == ident), None)
            if not entry:
                raise ValueError("Model is no longer installed.")
            if self.pending_local():
                raise ValueError("Wait for the model library task to finish.")
            if (self.manager.current or {}).get("id") == ident or self.manager.agent_owner:
                raise ValueError("Unload the model and finish active agent tasks first.")
            folder = Path(entry["path"])
            roots = [Path(p).resolve() for p in self.manager.roots]
            if not plain(folder) or not any(folder.resolve().is_relative_to(root) for root in roots):
                raise ValueError("Model is outside configured folders.")
            paths = (list(folder.glob("*.safetensors")) if entry["format"]=="safetensors"
                     else [p for p in folder.glob("*.gguf") if target_gguf(p)])
            if not paths and entry["format"]=="gguf":
                paths = list(folder.glob("*/*.gguf"))
            paths = sorted(p for p in paths if p.parent.name.lower() not in ("mtp","mmproj","dspark")
                           and target_gguf(p))
            if not paths or any(not plain(p) or not plain(p.parent) or not p.is_file() or
                                not p.resolve().is_relative_to(folder.resolve()) for p in paths):
                raise ValueError("No removable standalone weight files.")
            sizes = [(str(p.relative_to(folder)),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
            digest = hashlib.sha256(json.dumps([ident,sizes]).encode()).hexdigest()
            result = dict(files=[r[0] for r in sizes],bytes=sum(r[1] for r in sizes),confirmation=digest)
            if confirmation is None:
                return result
            if confirmation != digest:
                raise ValueError("The model files changed. Review the deletion again.")
            stage = folder / (".mana-remove-"+uuid.uuid4().hex)
            stage.mkdir()
            moved = []
            try:
                for i,p in enumerate(paths):
                    temp = stage / str(i)
                    p.rename(temp)
                    moved.append((p,temp))
            except OSError:
                for p,temp in reversed(moved):
                    temp.rename(p)
                stage.rmdir()
                raise
            try:
                for _,temp in moved:
                    temp.unlink()
                stage.rmdir()
            finally:
                self.manager.refresh()
            return dict(deleted=len(moved),bytes=result["bytes"])
