"""Resumable, size-checked downloads with pinned SHA256 receipts."""
import hashlib
import json
import stat as file_stat
import time
import urllib.error
import urllib.request
from pathlib import Path


def sha256_file(path, progress=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 * 2**20), b""):
            digest.update(block)
            if progress:
                progress(source.tell())
    return digest.hexdigest()


def download(url, path, size=None, sha256=None, retries=5, progress=None, *, _repair=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    receipt = path.with_name(path.name + ".verified.json")
    if path.exists():
        stat = path.stat()
        if size is not None and stat.st_size != size:
            raise ValueError("existing file has the wrong size: %s" % path)
        if receipt.exists():
            record = json.loads(receipt.read_text(encoding="utf-8"))
            if (record.get("url") == url and record.get("size") == stat.st_size
                    and record.get("mtime_ns") == stat.st_mtime_ns
                    and (sha256 is None or record.get("sha256") == sha256)):
                return record
        actual = sha256_file(path)
        if sha256 is not None and actual != sha256:
            raise ValueError("SHA256 mismatch in existing file: %s" % path)
    else:
        part = path.with_name(path.name + ".part")
        if part.is_symlink() or (part.exists() and (not part.is_file() or part.stat().st_nlink != 1 or
                getattr(part.lstat(), "st_file_attributes", 0) & file_stat.FILE_ATTRIBUTE_REPARSE_POINT)):
            raise ValueError("Unsafe partial download path")
        if size == 0 and not part.exists():
            part.touch(exist_ok=False)
        for attempt in range(retries):
            offset = part.stat().st_size if part.exists() else 0
            if size is not None and offset > size:
                part.unlink()
                offset = 0
            if size is not None and offset == size:
                break
            headers = {"User-Agent": "Mana Engine/0.1", "Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = "bytes=%d-" % offset
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=90) as response:
                    if offset and response.status != 206:
                        raise ValueError("server did not honor resume range for %s" % path.name)
                    if response.status == 206:
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith("bytes %d-" % offset):
                            raise ValueError("unexpected Content-Range: %s" % content_range)
                        total = content_range.rsplit("/", 1)[-1]
                        if size is not None and total != str(size):
                            raise ValueError("remote file size changed: %s" % path.name)
                    before = last = time.monotonic()
                    transferred = 0
                    with part.open("ab" if offset else "wb") as output:
                        while True:
                            block = response.read(4 * 2**20)
                            if not block:
                                break
                            if size is not None and offset + transferred + len(block) > size:
                                raise ValueError("remote file exceeds expected size")
                            output.write(block)
                            transferred += len(block)
                            if progress:progress(offset + transferred)
                            now = time.monotonic()
                            if now - last >= 10:
                                print("%s: %.2f / %s GiB, %.1f MiB/s" %
                                      (path.name, (offset + transferred) / 2**30,
                                       "%.2f" % (size / 2**30) if size else "?",
                                       transferred / 2**20 / max(now - before, .001)), flush=True)
                                last = now
                if size is not None and part.stat().st_size != size:
                    raise OSError("incomplete download: %s" % path.name)
                break
            except (OSError, urllib.error.URLError) as error:
                if attempt + 1 == retries:
                    raise
                print("download retry %d: %s" % (attempt + 1, error), flush=True)
                time.sleep(min(2**attempt, 15))
        print("verifying SHA256: %s" % path.name, flush=True)
        actual = sha256_file(part)
        if sha256 is not None and actual != sha256:
            # Restart only this unverified shard. Keep verified siblings and the
            # final bad part for inspection if the server returns corrupt data twice.
            if _repair:
                part.unlink()
                if progress:
                    progress(0)
                return download(url, path, size, sha256, retries, progress, _repair=False)
            raise ValueError("SHA256 mismatch: %s; partial file retained for inspection" % part)
        part.replace(path)
    stat = path.stat()
    record = {"url": url, "size": stat.st_size, "sha256": actual,
              "mtime_ns": stat.st_mtime_ns, "expected_sha256": sha256}
    temporary = receipt.with_name(receipt.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
    temporary.replace(receipt)
    return record
