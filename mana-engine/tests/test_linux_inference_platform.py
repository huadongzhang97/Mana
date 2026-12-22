import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux inference platform")
class LinuxPlatformTests(unittest.TestCase):
    def test_shared_checkout_keeps_elf_files_in_linux_runtime(self):
        from unittest.mock import patch
        from mana_engine import layout
        env = {"WSL_DISTRO_NAME": "Ubuntu"}
        with patch.object(layout, "SOURCE_ROOT", Path("/mnt/h/project/Mana Engine")), patch.dict(os.environ, env, clear=True):
            with patch.object(layout, "local_settings", return_value={"runtime_root": ".."}):
                self.assertEqual(layout._runtime_root(), Path.home() / "mana-engine-linux")
            with patch.object(layout, "local_settings", return_value={"runtime_root": "/tmp/mana_engine-local"}):
                self.assertEqual(layout._runtime_root(), Path("/tmp/mana_engine-local"))
            with patch.dict(os.environ, {"MANA_ENGINE_RUNTIME_ROOT": "/tmp/mana_engine-explicit"}):
                self.assertEqual(layout._runtime_root(), Path("/tmp/mana_engine-explicit"))
        self.assertEqual(layout.native_artifact_path("build/hf/quant_cuda.dll").name, "libquant_cuda.so")
        self.assertEqual(layout.project_path("build/hf/quant_cuda.dll").name, "quant_cuda.dll")

    def test_registered_arena_address_stays_stable_across_partial_pages(self):
        from mana_engine.core.virtual_arena import VirtualArena
        arena = VirtualArena(8193)
        try:
            arena.commit_through(1)
            arena.buffer[0] = 42
            pointer = arena.address
            arena.commit_through(8193)
            arena.buffer[8192] = 13
            self.assertEqual(arena.address, pointer)
            self.assertEqual((arena.buffer[0], arena.buffer[8192]), (42, 13))
            with self.assertRaises(ValueError):
                arena.commit_through(8194)
        finally:
            arena.close()
        arena.close()

    @unittest.skipUnless(shutil.which("systemd-run") and
                         Path(f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 0}/bus").is_socket(),
                         "requires a user systemd manager")
    def test_cgroup_applies_resident_and_swap_limits_before_worker_starts(self):
        from mana_engine.core.linux_bounded_process import LinuxBoundedProcess
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/"worker.log"
            proc = LinuxBoundedProcess([sys.executable, "-c", "print('ready', flush=True); input()"],
                                       os.environ.copy(), Path.cwd(), log, 96 << 20, 64 << 20)
            try:
                import select
                self.assertTrue(select.select([proc.stdout], [], [], 15)[0])
                self.assertEqual(proc.stdout.readline().strip(), "ready", log.read_text())
                snap = proc.snapshot()
                self.assertGreater(snap["memory_current_bytes"], 0)
                self.assertEqual(snap["memory_max_bytes"], 64 << 20)
                self.assertEqual(snap["memory_swap_max_bytes"], 32 << 20)
                proc.stdin.write("\n")
                proc.stdin.flush()
                self.assertEqual(proc.wait(10), 0)
            finally:
                proc.close()

    @unittest.skipUnless(shutil.which("systemd-run") and
                         Path(f"/run/user/{os.getuid() if hasattr(os, 'getuid') else 0}/bus").is_socket(),
                         "requires a user systemd manager")
    def test_closing_scope_terminates_worker_descendants(self):
        import select
        import time
        from mana_engine.core.linux_bounded_process import LinuxBoundedProcess
        script = "import subprocess; p = subprocess.Popen(['sleep', '120']); print(p.pid, flush=True); input()"
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "worker.log"
            proc = LinuxBoundedProcess([sys.executable, "-c", script], os.environ.copy(),
                                       Path.cwd(), log, 96 << 20, 64 << 20)
            try:
                self.assertTrue(select.select([proc.stdout], [], [], 15)[0])
                child = int(proc.stdout.readline())
                self.assertIn(proc.scope_name, Path(f"/proc/{child}/cgroup").read_text())
            finally:
                proc.close()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                try:
                    state = Path(f"/proc/{child}/stat").read_text().rsplit(") ", 1)[1][0]
                # procfs reports ENOENT before open, or ESRCH if reaped during read.
                except (FileNotFoundError, ProcessLookupError):
                    return
                if state == "Z":
                    return
                time.sleep(.05)
            self.fail("child still running after the bounded worker was closed")
