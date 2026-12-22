"""Native release checks without loading a GPU or a workspace."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock
from zipfile import ZipFile

from mana_engine import release


class ReleaseTests(TestCase):
    def test_minimax_linux_packages_the_compiled_cpu_dependency(self):
        if os.name == 'nt':
            self.skipTest("Linux shared libraries")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            quant = root / "minimax/libquant_cpu.so"
            for target in ("ggml-build", "ggml-build-avx2"):
                libs = quant.parent / target / "bin"
                libs.mkdir(parents=True)
                for name in ("libggml-cpu.so.0", "libggml-base.so.0"):
                    (libs / name).write_bytes(target.encode())
            for target in ("ggml-build", "ggml-build-avx2"):
                quant.write_bytes(f"$ORIGIN/{target}/bin".encode())
                with ZipFile(root / "data.zip", "w") as archive:
                    release.pack_extensions(archive, root, {"minimax": ["minimax/libquant_cpu.so"]},
                                            lambda *_: "", None)
                    self.assertIn(f"minimax/{target}/bin/libggml-cpu.so.0", archive.namelist())

    def test_build_requires_compatible_cuda_torch(self):
        with mock.patch("mana_engine.core.weight_runtime.load_torch") as load:
            load.return_value.__version__ = "2.7.1"
            load.return_value.version.cuda = "12.6"
            with self.assertRaisesRegex(RuntimeError, "2.8"):
                release.dependencies.build_torch()
            load.return_value.__version__ = "2.8.0"
            load.return_value.version.cuda = None
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                release.dependencies.build_torch()
            load.return_value.version.cuda = "12.6"
            self.assertIs(release.dependencies.build_torch(), load.return_value)

    def test_missing_extension_is_an_error(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with ZipFile(root / "data.zip", "w") as z, self.assertRaises(FileNotFoundError):
                release.pack_extensions(z, root, {"gpu": ["x.so"]}, None, None)

    def test_workers_relocate_verified_binaries_only(self):
        with TemporaryDirectory() as folder, mock.patch.dict(
            release.dependencies.PROFILES, {"shared": "native"}, clear=True
        ), mock.patch.object(release, "source_fingerprint", return_value="test"):
            root = Path(folder)
            build = root / "build/native"
            build.mkdir(parents=True)
            exe = build / "test-worker"
            exe.write_bytes(b"example")
            data = {"engine": str(exe), "build_log": str(root / "local.log"),
                    "profile": "shared", "overlay_sha256": "test",
                    "engine_sha256": hashlib.sha256(b"example").hexdigest()}
            receipt = build / "engine.json"
            receipt.write_text(json.dumps(data))
            [(directory, file, exported)] = release.workers(root)
            self.assertEqual(directory, "native")
            self.assertEqual(file, exe.resolve())
            self.assertEqual(exported["engine"], "mana_engine-inference")
            self.assertNotIn("build_log", exported)
            self.assertEqual(json.loads(receipt.read_text()), data)
            exe.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                list(release.workers(root))
            data["engine"] = "../elsewhere"
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unexpected"):
                list(release.workers(root))
            data.update(engine=str(exe), overlay_sha256="old")
            receipt.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "stale"):
                list(release.workers(root))

    def test_launcher_uses_bundled_runtime(self):
        _, script = release.launcher()
        self.assertIn("MANA_ENGINE_RUNTIME_ROOT", script)
        self.assertIn("python -I -B -m mana_engine", script)
