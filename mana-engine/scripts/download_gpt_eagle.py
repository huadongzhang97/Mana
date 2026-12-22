"""Download a pinned, safetensors-only GPT-OSS draft checkpoint."""
import sys as _mana_engine_sys
from pathlib import Path as _ManaEnginePath
_mana_engine_assets = _ManaEnginePath(__file__).resolve().parents[1]
_mana_engine_import_root = (_mana_engine_assets if (_mana_engine_assets / 'mana_engine.py').is_file()
                        else _mana_engine_assets.parent.parent)
_mana_engine_sys.path.insert(0, str(_mana_engine_import_root))
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(project_path(".hf-cache")))


def main():
    from huggingface_hub import HfApi, snapshot_download

    repo = "lmsys/EAGLE3-gpt-oss-120b-bf16"
    revision = "21e624039fdac60defaaa74344e03da5627a8678"
    dest = project_path("models") / "EAGLE3-gpt-oss-120b-bf16"
    audit = runtime_path("runs", "downloads", dest.name, revision)
    audit.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    selected = ("config.json", "model.safetensors", "README.md")
    metadata = {
        "repo_id": repo, "revision": info.sha, "destination": str(dest),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }
    for item in info.siblings:
        if item.rfilename in selected:
            lfs = item.lfs
            metadata["files"][item.rfilename] = {
                "size": item.size,
                "expected_sha256": getattr(lfs, "sha256", None) if lfs else None,
            }
    print(json.dumps(metadata, indent=2), flush=True)
    snapshot_download(
        repo, revision=info.sha, local_dir=str(dest),
        allow_patterns=list(selected), max_workers=2,
    )
    for name, entry in metadata["files"].items():
        path = dest / name
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        entry["actual_sha256"] = digest.hexdigest()
        if entry["expected_sha256"]:
            if entry["actual_sha256"] != entry["expected_sha256"]:
                raise RuntimeError("Checkpoint hash mismatch: " + name)
        if path.stat().st_size != entry["size"]:
            raise RuntimeError("Checkpoint size mismatch: " + name)
    metadata["verified"] = True
    temporary = audit / "download.tmp"
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(temporary, audit / "download.json")
    print("Draft checkpoint downloaded and hashes verified.", flush=True)


if __name__ == "__main__":
    main()
