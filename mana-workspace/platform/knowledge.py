"""Upload-time indexing and cited retrieval for named tenant knowledge bases."""

import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
import threading


import numpy as np
from mana.agent.documents import units
from mana.agent.http_support import json_http

DOCUMENTS = {".pdf", ".docx", ".xlsx", ".pptx", ".txt", ".md", ".csv", ".json"}
_local_models = {}
_model_lock = threading.Lock()


def vectors(profile, texts, purpose):
    provider = profile["provider"]
    model = profile["model"]
    if provider == "local":
        from mana.agent.semantic import SemanticIndex

        key = (model, signature(profile))
        with _model_lock:
            if key not in _local_models:
                _local_models[key] = SemanticIndex(
                    model,
                    profile.get("threads", 2),
                    Path(tempfile.gettempdir()) / "mana-vector-cache.db",
                )
            encoder = _local_models[key]
        data = encoder.embed(texts)
    else:
        url = profile["url"]
        token = os.environ[profile["key_env"]] if profile.get("key_env") else None
        headers = {"Authorization": "Bearer " + token} if token else {}
        if provider in ("openai", "azure", "qwen", "jina", "compatible"):
            if provider == "azure" and token:
                headers = {"api-key": token}
            result = json_http(url, "POST", dict(model=model, input=texts), headers)
            rows = sorted(result["data"], key=lambda item: item["index"])
            if [r["index"] for r in rows] != list(range(len(texts))):
                raise ValueError("embedding response indices disagree")
            data = [r["embedding"] for r in rows]
        elif provider == "cohere":
            result = json_http(
                url,
                "POST",
                dict(
                    model=model,
                    texts=texts,
                    input_type="search_" + purpose,
                    embedding_types=["float"],
                ),
                headers,
            )
            data = result["embeddings"]["float"]
        elif provider == "gemini":
            name = model if model.startswith("models/") else "models/" + model
            requests = [
                dict(
                    model=name,
                    content=dict(parts=[dict(text=t)]),
                    taskType="RETRIEVAL_" + purpose.upper(),
                )
                for t in texts
            ]
            result = json_http(
                url, "POST", dict(requests=requests), {"x-goog-api-key": token}
            )
            data = [r["values"] for r in result["embeddings"]]
        elif provider == "huggingface":
            data = json_http_array(url, dict(inputs=texts, truncate=True), headers)
        else:
            raise ValueError("unknown embedding provider")
    values = np.asarray(data, dtype="<f4")
    if (
        values.ndim != 2
        or values.shape[0] != len(texts)
        or not values.shape[1]
        or not np.isfinite(values).all()
    ):
        raise ValueError("invalid embedding response shape or values")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("empty embedding")
    return values / norms


def json_http_array(url, body, headers):
    from mana.agent.http_support import open_http

    with open_http(
        url,
        "POST",
        json.dumps(body).encode(),
        dict(headers, **{"Content-Type": "application/json"}),
    ) as r:
        if not 200 <= r.status < 300:
            raise ValueError("embedding HTTP status " + str(r.status))
        raw = r.read(8 * 1024 * 1024 + 1)
        if len(raw) > 8 * 1024 * 1024:
            raise ValueError("embedding response exceeds limit")
        return json.loads(raw)


@lru_cache(maxsize=16)
def weight_digest(path, size, modified):
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def signature(profile):
    config = dict(profile)
    if profile["provider"] == "local":
        root = Path(profile["model"])
        if not all((root / name).is_file() for name in ("onnx/model_quantized.onnx", "tokenizer.json")):
            raise ValueError("Install the knowledge model in Workspace setup before using local search.")
        config.pop("model")
        config["weights"] = [
            weight_digest(str(p), p.stat().st_size, p.stat().st_mtime_ns)
            for p in (root / "onnx/model_quantized.onnx", root / "tokenizer.json")
        ]
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def index_signature(store, tenant, book, profile):
    current = signature(profile)
    if book.get("sample_locale") and book["signature"] is None:
        # Delay the three starter embeddings until the first search or import.
        # A failed encoder leaves all rows pending and the operation can be retried.
        kb = book["id"]
        with store.db() as db:
            rows = db.execute("SELECT file,unit,offset,text FROM chunks WHERE tenant=? AND kb=? AND vector IS NULL",
                              (tenant, kb)).fetchall()
        encoded = vectors(profile, [row["text"] for row in rows], "document") if rows else []
        with store.db() as db:
            db.execute("BEGIN IMMEDIATE")
            updated = db.execute(
                "UPDATE objects SET body=json_set(body,'$.signature',?) WHERE tenant=? AND kind='kb' AND id=? "
                "AND json_extract(body,'$.signature') IS NULL", (current, tenant, kb))
            if updated.rowcount:
                db.executemany("UPDATE chunks SET vector=? WHERE tenant=? AND kb=? AND file=? AND unit=? AND offset=? AND vector IS NULL",
                               [(v.tobytes(), tenant, kb, row["file"], row["unit"], row["offset"]) for row, v in zip(rows, encoded)])
        return store.get(tenant, "kb", kb)["signature"] == current
    return book["signature"] == current


def ingest(store, tenant, kb, name, data, profiles):
    from mana.agent.authoring import check_package

    if Path(name).suffix.lower() not in DOCUMENTS:
        raise ValueError("unsupported document")
    book = store.get(tenant, "kb", kb)
    profile = profiles[book["profile"]]
    if not index_signature(store, tenant, book, profile):
        raise ValueError("embedding profile changed; import into a new knowledge base")
    key = hashlib.sha256(data).hexdigest()
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("upload" + Path(name).suffix.lower())
        path.write_bytes(data)
        if path.suffix in {".docx", ".xlsx", ".pptx"}:
            check_package(path)
        _, parts = units(path)
        width = 96 if profile["provider"] == "local" else 480
        for unit, get in parts:
            content = get()
            for start in range(0, len(content), width - width // 8):
                snippet = content[start : start + width].strip()
                if snippet:
                    rows.append((unit, start, snippet))
                if len(rows) > 12000:
                    raise ValueError("document exceeds chunk limit")
    if not rows:
        raise ValueError("no extractable text")
    records = []
    for i in range(0, len(rows), 16):
        batch = rows[i : i + 16]
        encoded = vectors(profile, [x[2] for x in batch], "document")
        records.extend(
            (tenant, kb, key, *row, vec.tobytes()) for row, vec in zip(batch, encoded)
        )
    document = dict(id=kb + "-" + key, kb=kb, name=name, chunks=len(rows), digest=key)
    with store.db() as db:
        db.execute(
            "DELETE FROM chunks WHERE tenant=? AND kb=? AND file=?", (tenant, kb, key)
        )
        db.executemany("INSERT INTO chunks VALUES(?,?,?,?,?,?,?)", records)
        store.put(tenant, "document", document, db)
    return document


def retrieve(store, tenant, books, query, profiles, limit=5):
    matches = []
    queries = {}
    for kb in dict.fromkeys(books):
        book = store.get(tenant, "kb", kb)
        profile = profiles[book["profile"]]
        if not index_signature(store, tenant, book, profile):
            raise ValueError("knowledge base requires reindexing")
        if book["profile"] not in queries:
            queries[book["profile"]] = vectors(profile, [query], "query")[0]
        with store.db() as db:
            for row in db.execute(
                "SELECT c.file,c.unit,c.offset,c.text,c.vector,json_extract(d.body,'$.name') AS name "
                "FROM chunks c LEFT JOIN objects d ON d.tenant=c.tenant AND d.kind='document' AND d.id=c.kb||'-'||c.file "
                "WHERE c.tenant=? AND c.kb=?",
                (tenant, kb),
            ):
                score = float(
                    np.dot(
                        queries[book["profile"]],
                        np.frombuffer(row["vector"], dtype="<f4"),
                    )
                )
                matches.append(
                    dict(
                        kb=kb,
                        file=row["file"],
                        name=row["name"],
                        unit=row["unit"],
                        offset=row["offset"],
                        text=row["text"],
                        score=score,
                    )
                )
    return sorted(matches, key=lambda m: -m["score"])[:limit]
