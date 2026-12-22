"""Select verified native workers and portable assets for a workspace release."""

import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile


def add_payload(command, checkout, runtime, scratch, cuda, embeddings):
    def data(source, destination, binary=False):
        if not source.exists():
            raise FileNotFoundError(source)
        command.extend(
            [
                "--add-binary" if binary else "--add-data",
                str(source.absolute()) + os.pathsep + destination,
            ]
        )

    from mana_engine.layout import PROJECT_ROOT as mana_engine_root
    for base, package, folder in ((checkout, "mana", "configs"),
                                   (mana_engine_root, "mana_engine", "configs"),
                                   (mana_engine_root, "mana_engine", "native")):
        source = scratch / package / "assets" / folder
        shutil.copytree(base / folder, source,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo",
                            "local-models.json", "*-runtime.json", "*-bandwidth.json",
                            ".env*", "*.key", "*.pem", "*.secret", "*.sqlite*", "*.db", "*.log"))
        data(source, package + "/_assets/" + folder)
    from mana_engine.dependencies import PRODUCTS
    for filename in (
        "build_deepseek41.py", "native_specialize.py", "native_build_deps.py", "linux_native.py",
        *("build_" + part + ".py" for part in PRODUCTS),
    ):
        data(mana_engine_root / "scripts" / filename, "mana_engine/_assets/scripts")
    for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
        data(checkout / filename, "mana/_assets")
        data(mana_engine_root / filename, "mana_engine/_assets")
    data(checkout / "OFL-Mana-UI-SC.txt", "mana/_assets")
    if embeddings:
        data(
            embeddings / "onnx/model_quantized.onnx",
            "mana/_assets/.agent-models/embeddings/onnx",
        )
        data(embeddings / "tokenizer.json", "mana/_assets/.agent-models/embeddings")
    if runtime is None:
        return
    from mana_engine.release import pack_extensions, workers, runtime_libraries
    # Default model routes use these libraries from an isolated Python worker.
    # Do not collect the packaging machine's Torch installation or build logs.
    from mana_engine.dependencies import product_error
    from mana_engine.layout import native_library_name
    # PyInstaller can reclassify even --add-data DLLs as binary dependencies,
    # pulling the builder's Torch/CUDA transitively into the main executable.
    # Opaque archive members keep the original library bytes and ABI intact.
    archive = scratch / "inference-libs.zip"
    with ZipFile(archive, "w") as extensions:
        pack_extensions(extensions, runtime / "build", PRODUCTS, product_error, native_library_name)
    data(archive, "mana_engine/_assets")
    for directory, executable, record in workers(runtime):
        dest = "mana_engine/_assets/build/" + directory
        packed = scratch / (directory + ".zip")
        with ZipFile(packed, "w") as z:
            z.write(executable, record["engine"])
        data(packed, dest)
        temp = scratch / directory / "engine.json"
        temp.parent.mkdir()
        temp.write_text(json.dumps(record), encoding="utf-8")
        data(temp, dest)
    if cuda:
        for src in runtime_libraries(cuda):
            if src.is_symlink():
                dst = scratch / src.name
                shutil.copy2(src, dst)
                src = dst
            data(src, ".")
