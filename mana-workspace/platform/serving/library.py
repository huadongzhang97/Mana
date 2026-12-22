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
        meta = len(parts) == 1 and leaf in METADATA and (
            leaf != "model.safetensors.index.json" or item["format"] == "safetensors")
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


def _validate_repo(repo, revision):
    if (not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", repo)
            or ".." in repo or not isinstance(revision, str) or
            (revision and not re.fullmatch(r"[a-f0-9]{40}", revision))):
        raise ValueError("Enter a public Hugging Face repository as owner/model.")


def _repository(repo, revision=""):
    _validate_repo(repo, revision)
    snapshot = "/revision/" + revision if revision else ""
    req = Request("https://huggingface.co/api/models/"+repo+snapshot+"?blobs=true",
                  headers={"User-Agent": "Mana"})
    with urlopen(req, timeout=30) as response:
        info = json.loads(response.read((16 << 20)+1))
    if (not isinstance(info, dict) or not isinstance(info.get("siblings"), list)
            or len(info["siblings"]) > 20000 or not re.fullmatch("[a-f0-9]{40}", info.get("sha") or "")
            or revision and info["sha"] != revision):
        raise ValueError("Invalid repository revision.")
    return info


def _variants(repo, info):
    """Expose complete variants only. The server derives all file names and hashes."""
    revision = info["sha"]
    choices = {}
    metadata = []
    for entry in info["siblings"]:
        name = entry["rfilename"]
        parts = name.split("/")
        leaf = parts[-1]
        if any(not safe_file(p) or p.startswith(".") or p.endswith(".") or
               p.lower() in ("mtp","mmproj","dspark","eagle3","dflash","adapter") for p in parts):
            continue
        if name in METADATA:
            metadata.append(entry)
        elif leaf.endswith(".gguf") and target_gguf(Path(leaf)) and not leaf.lower().startswith(("adapter", "lora-")):
            variant = re.sub(r"-\d{5}-of-\d{5}\.gguf$", ".SHARDS.gguf", name)
            choices.setdefault(("gguf",variant), []).append(entry)
        elif len(parts)==1 and leaf.endswith(".safetensors") and not leaf.startswith("adapter"):
            choices.setdefault(("safetensors","Safetensors"), []).append(entry)
    rows = []
    for (fmt, selector), entries in sorted(choices.items()):
        if fmt == "safetensors" and not {"config.json", "model.safetensors.index.json"} <= {
                e["rfilename"] for e in metadata}:
            continue
        if any(not re.fullmatch("[a-f0-9]{64}", (e.get("lfs") or {}).get("sha256") or "") for e in entries):
            continue
        item = dict(repo=repo, revision=revision, format=fmt, selector=selector)
        try:
            # GGUF contains its own metadata and tokenizer. Never import repository scripts.
            _, files = manifest(item, dict(sha=revision, siblings=entries + (
                metadata if fmt == "safetensors" else [])))
        except ValueError:
            continue
        if any(size <= 0 for _,_,size,_ in files):
            continue
        digest = hashlib.sha256(json.dumps([item, sorted(files)], sort_keys=True).encode()).hexdigest()[:24]
        label = selector.replace(".SHARDS.gguf", ".gguf")
        rows.append(dict(item, id="hf-"+digest, model=repo.split("/")[1], variant=label,
                         total=sum(f[2] for f in files), count=len(entries), files=files))
    if not rows:
        raise ValueError("No complete GGUF or indexed Safetensors weights with SHA256 found.")
    return rows


def public_variants(repo):
    info = _repository(repo)
    return dict(repo=repo, revision=info["sha"], variants=[
        {k: v for k,v in row.items() if k in ("id","variant","total","count","format")}
        for row in _variants(repo, info)])


class _TransferStopped(Exception):
    """A cooperative stop leaves verified shards and resumable partials in staging."""


class ModelLibrary:
    def __init__(self, manager):
        self.manager = manager
        self.job = {}
        self.lock = threading.RLock()
        self.waiting = deque()
        self.recent = deque(maxlen=12)
        self.running = False
        self.paused = []
        self.stop_request = None
        self.journal = (Path(manager.directory) / "transfers.json"
                        if hasattr(manager, "directory") else None)
        if self.journal and self.journal.is_file():
            try:
                saved = json.loads(self.journal.read_text(encoding="utf-8"))
                if not isinstance(saved, list):
                    raise ValueError
                for row in saved:
                    if (not isinstance(row, dict) or row.get("kind") not in (None, "prepare", "auxiliary", "verify")
                            or not all(isinstance(row.get(k), str) for k in ("id","root","task_id","model","variant"))):
                        raise ValueError
                    self.paused.append(dict(row, state="paused"))
            except (ValueError, OSError):
                self.paused.clear()
                self.recent.append(dict(task_id="recovery", model="Queue", state="failed",
                                        error="Could not read saved tasks. Add downloads again."))

    def _save(self):
        if not self.journal:
            return
        rows = [j for j in (self.job, *self.waiting, *self.paused)
                if j.get("state") in ("preparing","downloading","queued","paused")]
        tmp = self.journal.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.journal)
            self.save_error = False
        except OSError:
            self.save_error = True

    def _checkpoint(self):
        if self.stop_request:
            raise _TransferStopped

    def control(self, action, task_id):
        with self.manager.lock, self.lock:
            for job in self.paused:
                if job["task_id"] != task_id:
                    continue
                if action == "cancel":
                    self.paused.remove(job)
                    self._save()
                    return self.status()
                if action == "resume":
                    # Re-derive every path, revision and key from the live catalog.
                    if job.get("remote"):
                        self.start_public(job["id"], job["root"], **job["remote"])
                    elif job.get("kind"):
                        self.start_local(job["kind"], job["id"], job["root"], job.get("reference"))
                    else:
                        self.start(job["id"], job["root"])
                    return self.status()
            if (action in ("pause", "cancel") and self.job.get("task_id") == task_id
                    and self.job.get("kind") != "prepare"
                    and self.job.get("state") in ("preparing","downloading")):
                self.stop_request = action
                return self.status()
            raise ValueError("The transfer is no longer available.")

    def status(self):
        with self.lock:
            active = [self.job] if self.job.get("state") in ("preparing", "downloading") else []
            jobs = [dict(j) for j in (*active, *self.waiting, *self.paused, *self.recent)]
            if active and self.stop_request:
                jobs[0]["stopping"] = self.stop_request
            if getattr(self, "save_error", False):
                jobs.append(dict(task_id="save", model="Queue", state="failed",
                                 error="Cannot save the queue. Check free space and permissions."))
            return {**self.job, "jobs": jobs}

    def update(self, **values):
        with self.lock:
            if values.get("state") not in ("completed", "failed"):
                self._checkpoint()
            previous = self.job.get("state")
            self.job.update(values)
            if values.get("state") in ("completed", "failed"):
                self.recent.appendleft(dict(self.job))
                self._save()
            elif previous != self.job.get("state") or "file" in values:
                self._save()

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

    def start_public(self, ident, destination, *, repo, revision):
        if not isinstance(ident, str) or not re.fullmatch("hf-[a-f0-9]{24}", ident) or not destination:
            raise ValueError("Select a weight variant and destination.")
        if not isinstance(revision,str) or not re.fullmatch("[a-f0-9]{40}", revision):
            raise ValueError("Select a pinned repository revision.")
        _validate_repo(repo, revision)
        root = Path(destination).resolve(strict=True)
        with self.manager.lock, self.lock:
            for job in (self.job, *self.waiting):
                if job.get("state") in ("preparing","downloading","queued") and (
                        job["id"],job["root"]) == (ident,str(root)):
                    return self.status()
            self._target(root, ident)
            return self._enqueue(dict(task_id=uuid.uuid4().hex, id=ident, model=repo, variant=revision[:8],
                                      remote=dict(repo=repo, revision=revision), state="queued", done=0,
                                      total=0, root=str(root)))

    def _enqueue(self, job):
        self.paused[:] = [j for j in self.paused if
                          (j["id"], j.get("kind"), j["root"]) != (job["id"], job.get("kind"), job["root"])]
        if self.running:
            self.waiting.append(job)
            self._save()
        else:
            self.job = job
            job["state"] = "preparing"
            self._save()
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
        matches = [m for m in self.manager.models if m["id"] == ident]
        if len(matches) > 1:
            raise ValueError("Ambiguous model ID. Refresh the model library.")
        row = matches[0] if matches else None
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
            key = row.get("checkpoint") or checkpoint(row["name"])
            refs = [dict(id=m["id"], name=m["name"]) for m in self.manager.models
                    if m["family"] == "qwen" and m["format"] == "gguf" and
                    m.get("compatibility") != "unsupported" and
                    (not key or (m.get("checkpoint") or checkpoint(m["name"])) == key)]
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
            if kind == "verify":
                root = str(next(Path(r).resolve() for r in self.manager.roots if Path(entry["path"]).resolve().is_relative_to(Path(r).resolve())))
            self._destination(root)
            if kind == "verify":
                paths = self._weights(entry)
                label, key, total = "SHA256", ident, sum(p.stat().st_size for p in paths)
            elif kind == "prepare":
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
        with self.manager.lock, self.lock:
            self._checkpoint()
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
                    self._save()
                    return self.status()
            raise ValueError("Only waiting downloads can be removed.")

    def _drain(self):
        while True:
            job = self.job
            try:
                with self.lock:
                    self._checkpoint()
                if job.get("kind") == "verify":
                    self._verify(job)
                elif job.get("kind") == "prepare":
                    self._prepare(job)
                elif job.get("kind") == "auxiliary":
                    self._auxiliary(job)
                else:
                    if job.get("remote"):
                        repo, revision = job["remote"]["repo"], job["remote"]["revision"]
                        info = _repository(repo, revision)
                        item = next((r for r in _variants(repo,info) if r["id"] == job["id"]), None)
                        if not item:
                            raise ValueError("Selected variant is no longer available.")
                        label = re.sub(r"[^a-zA-Z0-9_.-]+","-",item["variant"])[:54]
                        self.update(variant=item["variant"],name="hf-"+item["model"][:45]+"-"+label+"-"+item["id"][3:11])
                    else:
                        item = next(row for row in CATALOG if row["id"] == job["id"])
                    root = Path(job["root"])
                    with self.manager.lock:
                        target = self._target(root, job["name"])
                    self._fetch(item, root, target)
            except Exception as exc:
                with self.lock:
                    if self.stop_request:
                        job["state"] = "stopped"
                        if self.stop_request == "pause":
                            self.paused.append(dict(job, state="paused"))
                        self._save()
                    else:
                        self.update(state="failed", error=str(exc))
            with self.lock:
                self.stop_request = None
                if not self.waiting:
                    self.running = False
                    return
                self.job = self.waiting.popleft()
                self.job["state"] = "preparing"

    def _fetch(self, item, root, target):
        base = "https://huggingface.co/"
        if "files" in item:
            revision, files = item["revision"], item["files"]
        else:
            revision, files = manifest(item, _repository(item["repo"], item.get("revision", "")))
        stage = root / (".mana-download-"+item["id"]+"-"+revision)
        stage.mkdir(exist_ok=True)
        if not plain(stage) or stage.resolve().parent != root:
            raise ValueError("Invalid download staging folder.")
        expected = {leaf+s for _,leaf,_,_ in files for s in ("", ".part", ".verified.json", ".verified.json.tmp")}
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
        if "files" in item:
            from mana_engine.api import detect_model
            detect_model(stage)
        with self.manager.lock, self.lock:
            self._checkpoint()
            if root not in {Path(p).resolve() for p in self.manager.roots} or target.exists():
                raise ValueError("The destination changed during the download.")
            stage.rename(target)
            self.manager.refresh()
            self.update(state="completed",done=total)

    def _weights(self, entry):
        folder = Path(entry["path"])
        if entry["format"] not in ("gguf", "safetensors"):
            raise ValueError("Manage this native pack in its original folder.")
        if entry["format"] == "safetensors":
            paths = sorted(folder.glob("*.safetensors"))
            index = folder / "model.safetensors.index.json"
            if index.exists():
                if not plain(index) or not index.is_file():
                    raise ValueError("Invalid shard index.")
                names = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
                if names != {p.name for p in paths}:
                    raise ValueError("The model folder contains mixed or incomplete weights.")
        else:
            paths = sorted(p for mask in ("*.gguf", "*/*.gguf") for p in folder.glob(mask)
                           if p.parent.name.lower() not in ("mtp","mmproj","dspark","eagle3","dflash")
                           and not p.parent.name.startswith(".") and target_gguf(p))
        if not paths or any(not plain(p) or not plain(p.parent) or not p.is_file()
                            or p.stat().st_nlink != 1 or not p.resolve().is_relative_to(folder.resolve()) for p in paths):
            raise ValueError("No removable standalone weight files.")
        if len(paths) > 1 and (entry["format"] == "gguf" or not index.exists()):
            parts = [re.fullmatch(r"(.+)-(\d+)-of-(\d+)\.(gguf|safetensors)", p.name) for p in paths]
            if (not all(parts) or len({p.parent for p in paths}) != 1
                    or len({m[1] for m in parts}) != 1 or any(int(m[3]) != len(paths) for m in parts)
                    or {int(m[2]) for m in parts} != set(range(1,len(paths)+1))):
                raise ValueError("The model folder contains mixed or incomplete weights.")
        return paths

    def _verify(self, job):
        from mana_engine.api import sha256_file
        with self.manager.lock:
            paths = self._weights(self._installed(job["id"]))
        done = 0
        for path in paths:
            receipt = path.with_name(path.name+".verified.json")
            if not plain(receipt) or not receipt.is_file():
                raise ValueError("No saved SHA256 for this local file.")
            record = json.loads(receipt.read_text(encoding="utf8"))
            expected = record.get("expected_sha256") or record.get("sha256")
            self.update(state="downloading", file=path.name, done=done)
            if not expected or sha256_file(path, lambda n: self.update(done=done+n)) != expected:
                raise ValueError("SHA256 mismatch: "+path.name)
            done += path.stat().st_size
        self.update(state="completed",done=done)

    def retry(self, task_id):
        with self.manager.lock, self.lock:
            job=next((j for j in self.recent if j["task_id"]==task_id and j["state"]=="failed"),None)
            if not job:
                raise ValueError("The transfer is no longer available.")
            if job.get("remote"):
                return self.start_public(job["id"], job["root"], **job["remote"])
            if job.get("kind"):
                return self.start_local(job["kind"],job["id"],job["root"],job.get("reference"))
            return self.start(job["id"],job["root"])

    def remove(self, ident, confirmation=None):
        with self.manager.lock, self.lock:
            entry = self._installed(ident)
            if self.running or self.paused or self.waiting:
                raise ValueError("Wait for the model library task to finish.")
            if (self.manager.current or {}).get("id") == ident or self.manager.agent_owner:
                raise ValueError("Unload the model and finish active agent tasks first.")
            folder = Path(entry["path"])
            roots = [Path(p).resolve() for p in self.manager.roots]
            if not plain(folder) or not any(folder.resolve().is_relative_to(root) for root in roots):
                raise ValueError("Model is outside configured folders.")
            if entry.get("prepared"):
                raise ValueError("Remove the prepared copy before deleting its source.")
            paths = self._weights(entry)
            return self._remove_files(ident, folder, paths, confirmation)

    def _managed(self):
        """Enumerate owned files only. No client-supplied path is ever removed."""
        from mana_engine.layout import runtime_path
        from mana_engine.dependencies import PROFILES
        from mana_engine.api import receipt_path
        roots = {Path(r).resolve() for r in self.manager.roots}
        for root in sorted(roots):
            for folder in sorted(root.glob(".mana-download-*")):
                if not plain(folder) or not folder.is_dir():
                    continue
                item = next((m for m in CATALOG if re.fullmatch(
                    r"\.mana-download-"+re.escape(m["id"])+"-[a-f0-9]{40}",folder.name)),None)
                if re.fullmatch(r"\.mana-download-hf-[a-f0-9]{24}-[a-f0-9]{40}",folder.name):
                    item = {"model":"Hugging Face"}
                if item:
                    paths = [p for p in folder.iterdir() if safe_file(p.name) and
                             (p.name.endswith((".gguf",".safetensors",".part",".verified.json",".verified.json.tmp"))
                              or p.name in METADATA)]
                    yield "Partial download",item["model"],folder,paths,None
            for key, (kind,_,_,files) in DRAFTS.items():
                parent=root/".drafts"/key
                if not plain(parent.parent) or not plain(parent):
                    continue
                for name in (kind,".partial-"+kind):
                    folder=parent/name
                    if not plain(folder) or not folder.is_dir():
                        continue
                    names={Path(f[0]).name+s for f in files for s in ("",".part",".verified.json",".verified.json.tmp")}
                    yield ("Auxiliary model" if name==kind else "Partial download"),key+" · "+kind,folder,[
                        p for p in folder.iterdir() if p.name in names],None
        bindings=runtime_path("build","prepared-models","bindings")
        for receipt in sorted(bindings.glob("*.json")):
            if not plain(receipt) or not receipt.is_file():
                continue
            try:
                data=json.loads(receipt.read_text(encoding="utf8"))
                folder=Path(data["output"])
                source=Path(data["source"]["path"])
                if (not folder.is_absolute() or receipt!=receipt_path(source)
                        or not plain(folder) or not plain(folder.parent)
                        or folder.parent.name!=".mana-engine-prepared"
                        or folder.parent.parent.resolve() not in roots or not folder.is_dir()):
                    continue
                paths=[folder/f["name"] for f in data["files"] if safe_file(f["name"]) and f["name"].endswith(".gguf")]
                if (folder/"conversion.log").is_file():
                    paths.append(folder/"conversion.log")
                yield "Prepared weights",source.name,folder,paths,receipt
            except (OSError,TypeError,KeyError,ValueError):
                continue
        # Compiled engines, libraries, model weights and shared driver caches are excluded.
        for profile in sorted(set(PROFILES.values())):
            folder=runtime_path("build",profile)
            if not plain(folder) or not folder.is_dir():
                continue
            for parent,dirs,names in os.walk(folder):
                here=Path(parent)
                dirs[:]=[n for n in dirs if plain(here/n)]
                paths=[here/n for n in names if n.endswith((".obj",".o",".pch"))]
                if paths:
                    yield "Build cache",profile,here,paths,None

    def storage(self, key=None, confirmation=None):
        with self.manager.lock, self.lock:
            rows=[]
            for kind,label,folder,paths,receipt in self._managed():
                paths=sorted(paths)
                if not paths or any(not plain(p) or not p.is_file() or p.stat().st_nlink!=1
                                    or p.resolve().parent!=folder.resolve() for p in paths):
                    continue
                ident=hashlib.sha256((kind+str(folder.resolve())).encode()).hexdigest()
                if key is not None and key!=ident:
                    continue
                token=ident
                if receipt:
                    token+=hashlib.sha256(receipt.read_bytes()).hexdigest()
                view=self._remove_files(token,folder,paths,None)
                if key is None:
                    rows.append(dict(id=ident,kind=kind,label=label,**view))
                    continue
                if not confirmation or confirmation!=view["confirmation"]:
                    raise ValueError("The model files changed. Review the deletion again.")
                if (self.running or self.paused or self.waiting or self.manager.current or self.manager.agent_owner
                        or self.manager.installation["state"]=="running"):
                    raise ValueError("Unload models and finish or cancel pending tasks before cleaning storage.")
                result=self._remove_files(token,folder,paths,confirmation)
                if receipt:
                    receipt.unlink()
                    self.manager.refresh()
                if kind!="Build cache" and not any(folder.iterdir()):
                    folder.rmdir()
                return result
            if key is not None:
                raise ValueError("Refresh the model library.")
            return dict(items=rows)

    def _remove_files(self, ident, folder, paths, confirmation):
        sizes = [(str(p.relative_to(folder)),p.stat().st_size,p.stat().st_mtime_ns) for p in paths]
        digest = hashlib.sha256(json.dumps([ident,str(folder.resolve()),sizes]).encode()).hexdigest()
        result = dict(folder=str(folder), files=[r[0] for r in sizes],bytes=sum(r[1] for r in sizes),confirmation=digest)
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
