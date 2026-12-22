"""Lossless, sector-aligned expert sidecar for the pinned native Q2_0 model.

The original GGUFs are read-only inputs. No mmap, symlinks, requantization or
extra runtime cache is involved. Receipt validation follows the GGUF receipts.
"""
import hashlib
import json
import os
import struct
from pathlib import Path

from mana_engine.core.weight_adapters import EXPERT_INDEX_V3

HEADER = struct.Struct("<8sIIQQ")
MAGIC = b"MESHXPK1"
SECTOR = 4096


def layout(model):
    model = Path(model).resolve()
    manifest = json.loads((model / "qwen.json").read_text(encoding="utf-8"))
    if manifest["quantization"] != "GSQ-RCO-Q2_0":
        raise ValueError("expert packing currently supports GSQ-RCO-Q2_0 only")
    if not manifest.get("pack"):
        raise ValueError("sidecar creation requires an existing packed expert index; use GGUF shards directly for inference")
    index = model / manifest["pack"] / "native_experts.txt"
    raw = index.read_bytes()
    if not raw.startswith(EXPERT_INDEX_V3.encode("ascii")):
        raise ValueError("expert packing requires a v3 native expert index")
    import re
    match = re.search(rb"n_expert (\d+)", raw.splitlines()[0])
    if not match:
        raise ValueError("missing expert count")
    ne = int(match[1])
    rows = []
    files = {f["name"]: f for f in manifest["gguf"]}
    for line in raw.decode().splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) not in (8, 9):
            raise ValueError("unsupported expert index row")
        l, gu, down, offset, blob, gate, up, d = map(int, fields[:8])
        shard = fields[8] if len(fields) == 9 else manifest["gguf"][0]["name"]
        # This native Q2_0 layout has equal gate/up/down sizes, with no conversion.
        if l != len(rows) or gu != 42 or down != 42 or blob <= 0 or blob % 3 or shard not in files:
            raise ValueError("unsupported native Q2_0 layout")
        if offset != l * ne * blob:
            raise ValueError("nonuniform expert layout")
        if any(at < 0 or at + ne * (blob // 3) > files[shard]["size"] for at in (gate, up, d)):
            raise ValueError("expert role outside source file")
        rows.append(dict(layer=l, blob=blob, offsets=(gate, up, d), shard=shard))
    if not rows or ne <= 0 or len({r["blob"] for r in rows}) != 1:
        raise ValueError("uniform nonempty expert layout required")
    for name, entry in files.items():
        p = model / name
        stat = p.stat()
        receipt = json.loads(p.with_name(p.name + ".verified.json").read_text(encoding="utf-8"))
        if (stat.st_size != entry["size"] or receipt.get("size") != stat.st_size
                or receipt.get("mtime_ns") != stat.st_mtime_ns or receipt.get("sha256") != entry["sha256"]):
            raise ValueError("unverified source GGUF: " + name)
    provenance = dict(quantization=manifest["quantization"], sources=manifest["gguf"],
                      native_index_sha256=hashlib.sha256(raw).hexdigest())
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return model, rows, ne, identity, provenance


def prepare(model, output):
    model, rows, ne, identity, provenance = layout(model)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    receipt_path = output.with_name(output.name + ".json")
    temporary = output.with_name(output.name + ".partial")
    if output.exists() or temporary.exists() or receipt_path.exists():
        raise ValueError("use a new expert-pack path; existing artifacts are immutable")
    blob = rows[0]["blob"]
    stride = (blob + SECTOR - 1) // SECTOR * SECTOR
    header = HEADER.pack(MAGIC, len(rows), ne, blob, stride).ljust(SECTOR, b"\0")
    expected = hashlib.sha256()
    with temporary.open("xb") as dst:
        dst.write(header)
        expected.update(header)
        for row in rows:
            # Only one layer's three contiguous role arrays are temporarily held.
            roles = []
            with (model / row["shard"]).open("rb") as src:
                for offset in row["offsets"]:
                    src.seek(offset)
                    data = src.read(ne * blob // 3)
                    if len(data) != ne * blob // 3:
                        raise ValueError("short source read")
                    roles.append(data)
            per = blob // 3
            for e in range(ne):
                packed = b"".join(r[e * per:(e + 1) * per] for r in roles) + bytes(stride - blob)
                dst.write(packed)
                expected.update(packed)
            print("Packed layer %d/%d" % (row["layer"] + 1, len(rows)), flush=True)
        dst.flush()
        os.fsync(dst.fileno())
    actual = hashlib.sha256()
    with temporary.open("rb") as src:
        for block in iter(lambda: src.read(8 << 20), b""):
            actual.update(block)
    if actual.digest() != expected.digest():
        raise ValueError("expert pack read-back hash mismatch")
    temporary.rename(output)
    stat = output.stat()
    receipt = dict(schema=1, identity=identity, provenance=provenance, layers=len(rows), experts=ne,
                   blob_bytes=blob, stride=stride, size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                   sha256=actual.hexdigest(), readback_verified=True, original_quantized_bytes=True)
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def validate_pack(model, path):
    _, rows, ne, identity, _ = layout(model)
    path = Path(path).resolve()
    receipt = json.loads(path.with_name(path.name + ".json").read_text(encoding="utf-8"))
    stat = path.stat()
    blob = rows[0]["blob"]
    stride = (blob + SECTOR - 1) // SECTOR * SECTOR
    with path.open("rb") as src:
        header = src.read(HEADER.size)
    if (header != HEADER.pack(MAGIC, len(rows), ne, blob, stride)
            or receipt.get("schema") != 1 or receipt.get("identity") != identity
            or not receipt.get("readback_verified") or not receipt.get("original_quantized_bytes")
            or stat.st_size != SECTOR + len(rows) * ne * stride
            or receipt.get("size") != stat.st_size or receipt.get("mtime_ns") != stat.st_mtime_ns):
        raise ValueError("expert pack does not match its verified model/receipt")
    return receipt
