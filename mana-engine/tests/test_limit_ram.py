"""Windows launcher regressions: console inheritance, errors, and hard commit cap."""
import os
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "Windows Job Object launcher")
class LimitRamTests(unittest.TestCase):
    def test_resident_limit_is_separate_from_commit(self):
        payload=("from mana_engine.core.memory import process_memory; "
                 "x=bytearray(80*2**20); r=process_memory(); "
                 "assert r['process_peak_working_set_bytes'] <= 34*2**20, r; "
                 "assert r['process_current_private_bytes'] > 80*2**20, r; print('resident cap verified')")
        result=subprocess.run([sys.executable,str(ROOT/'scripts/limit_ram.py'),'--mib','256',
                               # Measure the immediate child rather than a Windows venv launcher's child.
                               '--working-set-mib','32','--',sys._base_executable,'-c',payload],
                              cwd=ROOT,capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('resident cap verified',result.stdout)

    def launch(self, payload, mib=256, console=False):
        options = {}
        if console:
            # Exercise console inheritance without opening a visible window.
            startup = subprocess.STARTUPINFO()
            startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
            startup.wShowWindow = subprocess.SW_HIDE
            options.update(startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return subprocess.run([sys.executable, str(ROOT / "scripts/limit_ram.py"),
                               "--mib", str(mib), "--", sys.executable, "-c", payload],
                              cwd=ROOT, capture_output=True, text=True, timeout=30, **options)

    def test_child_keeps_the_callers_console(self):
        result = self.launch("import ctypes; assert ctypes.windll.kernel32.GetConsoleCP() != 0", console=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Job process commit peak:", result.stdout)

    def test_stdout_stderr_and_exit_status_are_preserved(self):
        result = self.launch("import sys; print('child output', flush=True); "
                             "print('child error', file=sys.stderr, flush=True); sys.exit(7)")
        self.assertEqual(result.returncode, 7)
        self.assertIn("child output", result.stdout)
        self.assertIn("child error", result.stderr)
        self.assertIn("exit code alone does not establish", result.stderr)

    def test_commit_limit_remains_enforced(self):
        result = self.launch("import sys\ntry:\n bytearray(256 * 2**20)\n"
                             "except MemoryError:\n print('allocation blocked'); sys.exit(0)\n"
                             "sys.exit(9)", mib=64)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("allocation blocked", result.stdout)

    def test_ctrl_c_stops_a_child_that_ignores_the_signal(self):
        startup = subprocess.STARTUPINFO()
        startup.dwFlags = subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        payload = ("import ctypes, time; ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True); "
                   "print('ready', flush=True); time.sleep(60)")
        launcher = subprocess.Popen([sys.executable, str(ROOT / "scripts/limit_ram.py"),
                                     "--mib", "256", "--", sys.executable, "-c", payload],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    startupinfo=startup, creationflags=subprocess.CREATE_NEW_CONSOLE)
        try:
            self.assertEqual(launcher.stdout.readline().strip(), "ready")
            # Attach a separate helper to this test's hidden console only.
            signal_code = ("import ctypes, sys, time; k=ctypes.windll.kernel32; k.FreeConsole(); "
                           "assert k.AttachConsole(int(sys.argv[1])); k.SetConsoleCtrlHandler(None, True); "
                           "assert k.GenerateConsoleCtrlEvent(0, 0); time.sleep(.2)")
            sender = subprocess.run([sys.executable, "-c", signal_code, str(launcher.pid)],
                                    capture_output=True, text=True, timeout=5,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
            self.assertEqual(sender.returncode, 0, sender.stderr)
            stdout, stderr = launcher.communicate(timeout=5)
            self.assertEqual(launcher.returncode, 130, stderr)
            self.assertIn("stopping the limited process tree", stderr)
        finally:
            if launcher.poll() is None:
                launcher.kill()
            launcher.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
