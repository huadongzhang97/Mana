"""Model-bound local import for the shared native executor.

Imports are independent files under the workspace. Official source weights are
read-only. MXFP4 expert codes/scales are repacked, never requantized.
"""
from pathlib import Path
import hashlib,json,os,subprocess,sys
from mana_engine.layout import project_path
from mana_engine.core.download import sha256_file
from mana_engine.core.gguf_index import NativeGGUFIndex

def source_binding(source):
    source=Path(source).resolve();config=source/'config.json';index=source/'model.safetensors.index.json'
    mapping=json.loads(index.read_text(encoding='utf8'))['weight_map']
    files=[]
    for name in sorted(set(mapping.values())):
        path=(source/name).resolve()
        if source not in path.parents:raise ValueError('source shard escapes model directory')
        st=path.stat();files.append([name,st.st_size,st.st_mtime_ns])
    return dict(path=str(source),config_sha256=sha256_file(config),index_sha256=sha256_file(index),files=files)

def receipt_path(source):
    root=project_path('build/prepared-models/bindings')
    path=str(Path(source).resolve())
    def binding(value):
        return root/(hashlib.sha256(value.encode()).hexdigest()[:24]+'.json')
    previous=binding(path.casefold())
    if os.name=='nt':
        return previous
    current=binding('posix:'+path)
    if not current.exists() and previous.is_file():
        try:
            if json.loads(previous.read_text(encoding='utf8'))['source']['path']==path:
                return previous
        except (OSError,KeyError,TypeError,ValueError):
            pass
    return current

def resolve_import(source,verify=True):
    receipt=receipt_path(source)
    if not receipt.is_file():return None
    data=json.loads(receipt.read_text(encoding='utf8'))
    if data.get('schema')!=1 or data.get('source')!=source_binding(source):raise ValueError('prepared native import no longer matches source weights')
    root=Path(data['output']);paths=[]
    for item in data['files']:
        p=root/item['name'];st=p.stat()
        if st.st_size!=item['bytes'] or st.st_mtime_ns!=item['mtime_ns']:raise ValueError('prepared native weights changed')
        paths.append(p)
    if verify:
        index=NativeGGUFIndex(root)
        if index.metadata_sha256!=data['metadata_sha256']:raise ValueError('prepared native metadata changed')
        if index.architecture=='deepseek4' and any(t.qtype not in (0,30,26) for t in index.dense.values()):raise ValueError('prepared DeepSeek dense precision differs from original')
    return data

def converter_source():
    """Use the pinned source tree or extract its Python tools for prebuilt installs."""
    import runpy
    import tempfile
    import urllib.request
    import zipfile
    from mana_engine.layout import runtime_path
    from pathlib import PurePosixPath

    pin = runpy.run_path(str(project_path("native/deepseek41/patch.py")))
    revision = pin["REVISION"]
    folder = "llama.cpp-" + revision
    base = runtime_path("build", "deepseek41")
    for root in (base / folder, base / "converters" / folder):
        if all((root / f).is_file() for f in ("gguf-py/gguf/__init__.py",
                                              "conversion/deepseek.py", "convert_hf_to_gguf.py")):
            return root, revision
    cache = base / "converters"
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache) as work:
        archive = base / (revision + ".zip")
        if not archive.exists():
            archive = Path(work) / "source.zip"
            url = "https://codeload.github.com/danielhanchen/llama.cpp/zip/" + revision
            with urllib.request.urlopen(url, timeout=60) as response, archive.open("xb") as dst:
                import shutil
                shutil.copyfileobj(response, dst)
        if sha256_file(archive) != pin["ARCHIVE_SHA256"]:
            raise ValueError("Pinned converter archive checksum mismatch")
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                parts = PurePosixPath(name).parts
                if len(parts) < 2 or parts[0] != folder or ".." in parts:
                    continue
                if parts[1] in ("gguf-py", "conversion", "convert_hf_to_gguf.py") and name.endswith(".py"):
                    z.extract(name, work)
        try:
            (Path(work) / folder).rename(cache / folder)
        except OSError:
            if not (cache / folder / "convert_hf_to_gguf.py").is_file():
                raise
    return cache / folder, revision


def prepare_deepseek(source, output, python=None, progress=None):
    import tempfile
    from mana_engine import dependencies
    source, output = Path(source).resolve(), Path(output).resolve()
    report = progress or (lambda *args: None)
    config = json.loads((source / "config.json").read_text(encoding="utf8"))
    if (config.get("model_type") != "deepseek_v4" or config.get("expert_dtype") != "fp4"
            or config.get("quantization_config", {}).get("scale_fmt") != "ue8m0"):
        raise ValueError("Expected official DeepSeek V4 MXFP4 / power-of-two FP8 scales")
    binding = source_binding(source)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    report("tools", 0, 0)
    converter_root, revision = converter_source()
    converter = converter_root / "convert_hf_to_gguf.py"
    adapter = Path(__file__).with_name("import_deepseek_converter.py")
    python = python or os.environ.get("MANA_ENGINE_CONVERTER_PYTHON")
    if python:
        import shutil
        python = Path(shutil.which(str(python)) or python).absolute()
        if not python.is_file():
            raise FileNotFoundError("DeepSeek converter Python was not found")
    else:
        python = dependencies.env_python() if dependencies.has_managed() else dependencies._python()
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".prepare.lock"
    lock.touch(exist_ok=False)
    try:
        if any(f != lock for f in output.iterdir()):
            raise FileExistsError("Use an empty output directory")
        with tempfile.TemporaryDirectory(dir=output, prefix=".staging-") as tmp:
            stage = Path(tmp)
            env = dependencies.child_env()
            env.update(OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", TEMP=tmp, TMP=tmp, TMPDIR=tmp,
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            env.pop("PYTHONPATH", None)
            path = stage / "model.gguf"
            cmd = [str(python), "-B", "-u", "-X", "utf8", str(adapter), "--converter-source",
                   str(converter_root), str(source), "--outfile", str(path), "--outtype", "bf16",
                   "--no-mtp", "--use-temp-file"]
            report("converting", 0, 0)
            with (stage / "conversion.log").open("w", encoding="utf8") as log:
                with subprocess.Popen(cmd, env=env, cwd=stage, stdout=log, stderr=subprocess.STDOUT) as proc:
                    while True:
                        try:
                            rc = proc.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            report("converting", path.stat().st_size if path.exists() else 0, 0)
            if rc:
                with (stage / "conversion.log").open("rb") as log:
                    log.seek(max(0, log.seek(0, 2) - 1600))
                    tail = log.read().decode("utf8", "replace").strip().splitlines()
                detail = tail[-1][:260] if tail else str(rc)
                if any("ImportError" in line or "ModuleNotFoundError" in line for line in tail):
                    detail += ". Install mana-engine[deepseek-prepare] and set MANA_ENGINE_CONVERTER_PYTHON."
                raise RuntimeError("DeepSeek converter failed: " + detail)
            report("verifying", 0, 0)
            if source_binding(source) != binding:
                raise RuntimeError("Source changed during conversion")
            index = NativeGGUFIndex(stage)
            if any(t.qtype not in (0, 30, 26) for t in index.dense.values()):
                raise ValueError("Dense import unexpectedly changed precision")
            if index.architecture != "deepseek4" or any(t.qtype != 39 for t in index.experts):
                raise ValueError("Import did not preserve routed MXFP4 encoding")
            st = path.stat()
            digest = sha256_file(path, lambda n: report("verifying", n, st.st_size))
            files = [dict(name=path.name, bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=digest)]
            record = dict(schema=1, source=binding, output=str(output), files=files,
                          metadata_sha256=index.metadata_sha256, converter_revision=revision,
                          import_adapter_sha256=sha256_file(adapter), converter_sha256=sha256_file(converter),
                          command=cmd, expert_encoding="original MXFP4 codes and E8M0 scales repacked into GGUF",
                          dense_encoding="BF16/F32; original E4M3 times power-of-two scales is exactly representable in BF16",
                          quality_scope="weight encoding preserved; arithmetic and activation paths require numerical qualification")
            receipt = receipt_path(source)
            receipt.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", delete=False, dir=receipt.parent) as f:
                json.dump(record, f, indent=2)
            path.rename(output / path.name)
            (stage / "conversion.log").rename(output / "conversion.log")
            Path(f.name).replace(receipt)
            return record
    finally:
        lock.unlink()
