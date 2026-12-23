"""Hardware selection and cache invalidation without a GPU or network."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from mana_engine import dependencies as deps, hardware as hw, layout


class HardwareTests(unittest.TestCase):
    def test_worker_does_not_import_launchers_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            pkg = Path(folder) / "mana_engine"
            pkg.mkdir()
            (pkg / "__init__.py").write_text("marker = 1")
            (pkg.parent / "launcher_only.py").write_text("raise AssertionError")
            with patch.object(layout, "PACKAGE_ROOT", pkg):
                subprocess.run(deps.isolated(sys.executable,
                    "import importlib.util; assert mana_engine.marker == 1;"
                    "assert importlib.util.find_spec('launcher_only') is None"), check=True)

    def setUp(self):
        self.host = dict(platform="linux", machine="x86_64", features=["AVX2","FMA3"],
                         cpu="avx2", arch="89", gpu={"name":"test", "arch":"89"})

    def test_target_selection(self):
        with patch.dict(os.environ, {"MANA_ENGINE_CUDA_ARCH":""}):
            self.assertEqual(hw.cuda_arch(gpu=self.host["gpu"]), "89")
            self.assertEqual(hw.cuda_arch("120",self.host["gpu"]), "120")
            with self.assertRaisesRegex(RuntimeError,"NVIDIA"):
                hw.cuda_arch(gpu={})
        with patch.dict(os.environ, {"MANA_ENGINE_CUDA_ARCH":"90"}):
            self.assertEqual(hw.cuda_arch(gpu=self.host["gpu"]), "90")
        for bad in ("8.6", "native", "90;86", "86 & whoami", "sm_86"):
            with self.assertRaises(ValueError):
                hw.cuda_arch(bad)

    def test_tools_available_without_activating_venv(self):
        with patch.object(sys, "prefix", "test-env"), patch.dict(os.environ, {"PATH":"system"}), \
             patch.object(deps.shutil, "which", return_value="ninja"):
            deps._enable_local_tools()
            deps._enable_local_tools()
            self.assertEqual(os.environ["PATH"].split(os.pathsep), [str(Path(sys.executable).parent), "system"])

    def test_build_tool_versions_and_unusable_executables(self):
        with patch.object(hw.shutil, "which", side_effect=lambda name, path: name), \
             patch.object(hw, "_output", side_effect=["cmake version 3.23.5", "1.11.1",
                                                       "cmake version 4.0.1", "", "invalid", "1.13.2"]):
            self.assertEqual(hw._build_tools("current")[1], ["cmake>=3.24,<4"])
            self.assertEqual(hw._build_tools("current")[1], ["ninja>=1.11"])
            self.assertEqual(hw._build_tools("current")[1], ["cmake>=3.24,<4"])

    def test_only_setup_installs_missing_tools_and_reuses_them(self):
        tools = {"cmake": ["system/cmake", ["cmake version 3.28.3"]]}
        install = Mock()
        def lookup(path):
            if install.called and path.split(os.pathsep)[0] == "private":
                return dict(tools, ninja=["private/ninja", ["1.13.2"]]), []
            return tools, ["ninja>=1.11"]

        with patch.object(hw, "os", name="posix", pathsep=os.pathsep, environ={"PATH": "system"}), \
             patch.object(hw, "linux_compilers", return_value=("gcc", "g++", "g++")), \
             patch.object(hw.shutil, "which", side_effect=lambda name: name), \
             patch.object(hw, "_output", return_value="compiler"), \
             patch.object(hw, "build_tool_bin", return_value=Path("private")), \
             patch.object(hw, "_build_tools", side_effect=lookup):
            with self.assertRaisesRegex(RuntimeError, "ninja"):
                hw.toolchain(self.host, True, need_cuda=False)
            hw.toolchain(self.host, False, need_cuda=False, install_tools=install)
            install.assert_not_called()
            result = hw.toolchain(self.host, True, need_cuda=False, install_tools=install)
            self.assertEqual(result, hw.toolchain(self.host, True, need_cuda=False))
            self.assertEqual(result[1]["PATH"], "private" + os.pathsep + "system")
            self.assertEqual(hw.os.environ["PATH"], "system")
            install.assert_called_once_with(["ninja>=1.11"])

    def test_install_tools_private_venv_and_manual_fallback(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(layout, "RUNTIME_ROOT", Path(folder)), \
             patch.object(deps, "_run") as run:
            stages = []
            deps._install_build_tools(["ninja>=1.11"], None, stages.append)
            create, install = [call.args[0] for call in run.call_args_list]
            self.assertEqual(stages, ["build-tools"])
            self.assertEqual(create[-2:], ["venv", str(hw.build_tool_bin().parent)])
            self.assertEqual(Path(install[0]).parent, hw.build_tool_bin())
            self.assertIn("--only-binary=:all:", install)
            self.assertEqual(install[-1], "ninja>=1.11")
            run.side_effect = RuntimeError("offline")
            with self.assertRaisesRegex(RuntimeError, 'python -m pip install "ninja>=1.11"'):
                deps._install_build_tools(["ninja>=1.11"], None, stages.append)

    def test_all_skipped_is_not_ready(self):
        with patch.object(hw, "inspect", return_value=dict(self.host, machine="other")), \
             redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(deps.main(["doctor","--all","--json"]), 1)
            self.assertFalse(json.loads(buf.getvalue())["ready"])

    def test_real_cpu_requirements(self):
        flags = self.host["features"]
        self.assertEqual(hw.cpu_level(flags), "avx2")
        self.assertEqual(hw.cpu_level(["AVX2"]), "baseline")
        self.assertEqual(hw.cpu_level(flags+["AVX512F","AVX512BW","AVX512DQ","AVX512VL","AVX512VNNI"]), "avx512-vnni")
        self.assertFalse(hw.incompatible(deps.PROFILES,self.host))
        self.assertFalse(hw.incompatible(deps.PRODUCTS,self.host))
        with patch.object(hw, "inspect",return_value=dict(self.host, cpu="baseline")):
            with self.assertRaisesRegex(RuntimeError,"AVX2"):
                deps.setup(deps.target("glm"))

    def test_avx2_selection_and_cache_separation(self):
        features = self.host["features"]+["AVX512F","AVX512BW","AVX512DQ","AVX512VL"]
        with patch.dict(os.environ, {"MANA_ENGINE_CPU_ISA":"auto"}):
            self.assertEqual(hw.cpu_target(features),"avx512")
            self.assertEqual(hw.cpu_target(self.host["features"]),"avx2")
        with patch.dict(os.environ, {"MANA_ENGINE_CPU_ISA":"avx2"}), patch.object(hw,"cpu_features",return_value=features):
            self.assertEqual(hw.cpu_target(),"avx2")
            self.assertIn("/arch:AVX2" if os.name=="nt" else "-mavx2",hw.expert_flags())
            self.assertEqual(hw.cpu_target(["AVX"]),"baseline")
        with patch.dict(os.environ,{"MANA_ENGINE_CPU_ISA":"invalid"}), self.assertRaises(ValueError):
            hw.cpu_target(features)
        self.assertNotEqual(hw.fingerprint(dict(self.host,cpu_target="avx2"),{}),
                            hw.fingerprint(dict(self.host,cpu_target="avx512"),{}))

    def test_unsupported_target_and_missing_sdk(self):
        with patch.object(hw,"nvcc",return_value=None):
            with self.assertRaisesRegex(RuntimeError,"CUDA Toolkit"):
                hw.toolchain(self.host,False)
        with patch.object(hw,"nvcc",return_value="nvcc"), patch.object(hw,"_output",return_value="sm_86\nsm_90"):
            with self.assertRaisesRegex(RuntimeError,"sm_89"):
                hw.toolchain(self.host,False)

    def test_linux_fallback_host_compiler(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ,{},clear=True):
            root = Path(folder)
            header = root/"include/crt/host_config.h"
            header.parent.mkdir(parents=True)
            header.write_text("#if __GNUC__ > 12")
            with patch.object(hw,"_output",return_value="13"), patch.object(hw.shutil,"which",side_effect=lambda name:name):
                self.assertEqual(hw.linux_compilers(root/"bin/nvcc"),("gcc-12","g++-12","g++-12"))
                os.environ["CUDAHOSTCXX"]="custom"
                self.assertEqual(hw.linux_compilers(root/"bin/nvcc")[-1],"custom")

    def test_cache_detects_target_compiler_source_and_outputs(self):
        tools = {"nvcc":"test", "cuda":"12.6"}
        with tempfile.TemporaryDirectory() as folder, patch.object(layout, "RUNTIME_ROOT",Path(folder)), \
             patch.object(hw, "toolchain", return_value=(tools,{})):
            output, = deps.files("cuda")
            output.parent.mkdir(parents=True,exist_ok=True)
            output.write_bytes(b"lib")
            def pending(host):
                return deps._plan(("cuda",),host,{},None)[0]
            self.assertIn("cuda",pending(self.host))
            deps._save_cache("cuda",self.host,hw.fingerprint(self.host,tools),deps._inputs("cuda"))
            self.assertEqual(pending(self.host),{})
            self.assertIn("cuda",pending(dict(self.host,arch="90")))
            self.assertIn("cuda",pending(dict(self.host,features=["AVX2"])))
            with patch.object(deps,"_inputs",return_value="changed"):
                self.assertIn("cuda",pending(self.host))
            tools["cuda"]="12.8"
            self.assertIn("cuda",pending(self.host))
            tools["cuda"]="12.6"
            output.write_bytes(b"changed")
            self.assertIn("cuda",pending(self.host))

    def test_dry_run_never_probes_driver(self):
        with patch.object(hw,"gpu_info",side_effect=AssertionError), redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(deps.main(["setup","--model","qwen4","--json","--dry-run"]),0)
            self.assertEqual(json.loads(buf.getvalue())["components"],["qwen8"])

    def test_no_pinned_arch_in_builders(self):
        for script in layout.project_path("scripts").glob("build*.py"):
            self.assertNotRegex(script.read_text(encoding="utf8"), r"(compute_|sm_)86|default='86'")
