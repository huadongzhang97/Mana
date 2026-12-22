"""Immutable native sequence checkpoints. One controller thread owns the LRU and one writer drains it."""
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import json
import os
import re
import struct
import sys
import tempfile
import time
import uuid

from mana_engine.core.memory import available_memory

MIB = 1024**2
HEADER = struct.Struct("<8sQ32s32s")
MAGIC = b"ManaKV01"
NAME = re.compile(r"([0-9a-f]{64})-(\d{1,8})-([0-9a-f]{64})\.kv")


def _mib(name, default):
    value = int(os.getenv(name, str(default)))
    if not 0 <= value <= 1024*1024:
        raise ValueError(f"{name} must be a nonnegative MiB budget up to 1 TiB")
    return value * MIB


def _ids(tokens):
    data = array("i", tokens)
    if sys.byteorder != "little":
        data.byteswap()
    return data.tobytes()


def host_reservation(ram_gib):
    """In the chat server share an explicit host cache budget with the expert pager."""
    if ram_gib is None:
        return 0
    return min(_mib("MANA_ENGINE_CONTEXT_RAM_MIB",4096),int(ram_gib*2**30)//8)


@contextmanager
def _disk_lock(root):
    with (root/"cache.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock, fcntl.LOCK_UN)


class ContextCache:
    def __init__(self, identity, ram_bytes, disk_bytes, root, headroom=0):
        self.namespace = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.root = Path(root)
        self.ram_limit, self.disk_limit, self.headroom = ram_bytes, disk_bytes, headroom
        self.entries = OrderedDict()
        self.executor = ThreadPoolExecutor(1, thread_name_prefix="mana_engine-context-write")
        self.future = self.writing = self.transfer = self.pending = None
        self.last_write = {}
        self.stats = {}

    @classmethod
    def for_model(cls, model, ram_gib):
        ram = _mib("MANA_ENGINE_CONTEXT_RAM_MIB", 4096)
        # An explicit host budget also covers snapshots. Only use space beyond the expert payload.
        if ram_gib is not None:
            ram = min(ram, max(0, int(ram_gib * 2**30) - model.plan["ram_cache_limit_bytes"]))
        job = model.job
        identity = dict(binary=model.build["engine_sha256"], files=model.index.files,scope=model.context_cache_scope,
                        model=str(model.index.first_shard.resolve()), context=job["context"],
                        chunk=job["chunk"], placement=job["expert_execution"], gpu_mode=job["gpu_mode"],
                        cpu_experts=job["cpu_experts"], cpu_threads=job["cpu_threads"],
                        managed=job["managed"], execution=model.execution["environment"],
                        overrides={k:v for k,v in os.environ.items() if k.startswith(("MANA_ENGINE41_","MANA_ENGINE_QWEN_","MANA_ENGINE_EXPERT_"))})
        if job.get("mtp_model"):
            from mana_engine.core.download import sha256_file
            identity["mtp"] = dict(format=1, draft_sha256=sha256_file(job["mtp_model"]),
                                   draft_tokens=job["draft_tokens"], draft_gpu_cache_bytes=job["draft_gpu_cache_bytes"])
        root = os.environ.get("MANA_ENGINE_CONTEXT_CACHE_DIR") or Path.home()/".mana_engine"/"context-cache"
        return cls(identity, ram, _mib("MANA_ENGINE_CONTEXT_SSD_MIB", 8192), root, model.plan["ram_headroom_bytes"])

    def _path(self, key):
        n, digest = key
        return self.root/f"{self.namespace}-{n}-{digest}.kv"

    def _identity(self, key):
        return sha256(f"{self.namespace}:{key[0]}:{key[1]}".encode("ascii")).digest()

    def _files(self, all_models=False):
        if not self.root.is_dir():
            return
        pattern = "*.kv" if all_models else f"{self.namespace}-*.kv"
        for p in self.root.glob(pattern):
            match = NAME.fullmatch(p.name)
            if match and not p.is_symlink():
                yield p, (int(match[2]), match[3])

    def _reap(self, wait=False):
        if self.future and (wait or self.future.done()):
            self.last_write = self.future.result()
            self.future = self.writing = None

    def _drop(self, key):
        shm = self.entries.pop(key)
        try:
            shm.unlink()
        finally:
            shm.close()

    def _reserve(self, key, size):
        self._reap()
        if not 0 < size <= self.ram_limit or key in self.entries:
            return None
        used = sum(s.size for s in self.entries.values())
        for old in list(self.entries):
            if used + size <= self.ram_limit:
                break
            if old != self.writing:
                used -= self.entries[old].size
                self._drop(old)
        if used + size > self.ram_limit or min(available_memory().values()) < size + self.headroom:
            return None
        shm = SharedMemory(name="mana_engine_"+uuid.uuid4().hex, create=True, size=size)
        try:
            if sys.platform.startswith("linux"):
                # Guarantee backing for every page before the native process touches it.
                os.posix_fallocate(shm._fd, 0, size)
        except BaseException:
            shm.unlink()
            shm.close()
            raise
        self.entries[key] = shm
        return shm

    def lookup(self, tokens):
        start = time.perf_counter()
        packed = _ids(tokens)
        ondisk = dict((k,p) for p,k in self._files()) if self.disk_limit else {}
        keys = self.entries.keys() | ondisk.keys()
        digest, pos = sha256(), 0
        matches = []
        for n in sorted({n for n,_ in keys if 0 < n < len(tokens)}):
            digest.update(memoryview(packed)[pos:n*4])
            pos = n*4
            key = n, digest.hexdigest()
            if key in keys:
                matches.append(key)
        for key in reversed(matches):
            shm = self.entries.get(key)
            tier = "ram"
            if shm is None:
                tier = "ssd"
                path = ondisk[key]
                try:
                    with path.open("rb") as f:
                        header = f.read(HEADER.size)
                        if len(header) != HEADER.size:
                            continue
                        magic,size,identity,checksum = HEADER.unpack(header)
                        if magic != MAGIC or identity != self._identity(key) or size+HEADER.size != os.fstat(f.fileno()).st_size:
                            continue
                        shm = self._reserve(key,size)
                        if shm is None:
                            continue
                        if f.readinto(shm.buf) != size or sha256(shm.buf).digest() != checksum:
                            self._drop(key)
                            continue
                    try:
                        os.utime(path)
                    except OSError:
                        pass
                except OSError:
                    if shm is not None:
                        self._drop(key)
                    continue
            self.entries.move_to_end(key)
            self.transfer = key
            self.stats.update(lookup_ms=(time.perf_counter()-start)*1000, restore_bytes=shm.size)
            return dict(name=shm.name, size=shm.size, tokens=key[0], tier=tier)
        return {}

    def offer(self, tokens, size):
        key = len(tokens), sha256(_ids(tokens)).hexdigest()
        if key in self.entries:
            return {}
        shm = self._reserve(key,size)
        if shm is None:
            self.stats["capture_skipped"] = "capacity"
            return {}
        self.transfer = key
        return {"name": shm.name}

    def transferred(self, captured, ok):
        key, self.transfer = self.transfer, None
        if not ok:
            if key == self.writing:
                self._reap(wait=True)
            self._drop(key)
            self.stats["transfer_failed"] = True
            return
        if captured:
            self.pending = key
            self.stats["captured_bytes"] = self.entries[key].size

    def submit(self):
        key, self.pending = self.pending, None
        self._reap()
        if key is None or not self.disk_limit:
            return
        shm = self.entries[key]
        if self.future or shm.size+HEADER.size > self.disk_limit:
            self.stats["write_skipped"] = "busy_or_capacity"
            return
        self.writing = key
        self.future = self.executor.submit(self._write, key, shm)

    def status(self):
        self._reap()
        result = dict(ram_bytes=sum(entry.size for entry in self.entries.values()),
                      ram_entries=len(self.entries),write_in_progress=self.future is not None)
        if self.last_write:
            result["last_write_bytes"] = self.last_write["bytes"]
            result["last_write_ms"] = (self.last_write["end"]-self.last_write["start"])*1000
            if "error" in self.last_write:
                result["last_write_error"] = self.last_write["error"]
        return result

    def _write(self, key, shm):
        result = dict(start=time.perf_counter(), bytes=0)
        tmp = None
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            checksum = sha256(shm.buf).digest()
            with _disk_lock(self.root):
                # Holding the lock across publish bounds disk space across model workers.
                files = []
                for path,_ in self._files(all_models=True):
                    st = path.stat()
                    files.append((st.st_mtime_ns,path,st.st_size))
                target = self._path(key)
                used = sum(row[2] for row in files)
                count = len(files)
                for _,path,size in sorted(files):
                    if used+shm.size+HEADER.size<=self.disk_limit and count<256:
                        break
                    path.unlink(missing_ok=True)
                    used -= size
                    count -= 1
                for leftover in self.root.glob(".mana_engine-context-*.tmp"):
                    leftover.unlink(missing_ok=True)
                with tempfile.NamedTemporaryFile(dir=self.root, prefix=".mana_engine-context-", suffix=".tmp", delete=False) as f:
                    tmp = Path(f.name)
                    result["io_start"] = time.perf_counter()
                    f.write(HEADER.pack(MAGIC,shm.size,self._identity(key),checksum))
                    f.write(shm.buf)
                    f.flush()
                    os.fsync(f.fileno())
                    result["io_end"] = time.perf_counter()
                os.replace(tmp,target)
                result["bytes"] = shm.size
        except OSError as exc:
            result["error"] = str(exc)
        finally:
            if tmp is not None:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
        result["end"] = time.perf_counter()
        return result

    def reset(self, delete_disk=False):
        self._reap(wait=True)
        self.pending = self.transfer = None
        for key in list(self.entries):
            self._drop(key)
        if delete_disk and self.root.is_dir():
            with _disk_lock(self.root):
                for path,_ in self._files():
                    path.unlink(missing_ok=True)

    def close(self):
        self.executor.shutdown(wait=True)
        self.reset()
