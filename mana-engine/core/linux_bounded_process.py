"""Start a native worker in a transient, user-owned cgroup v2 scope."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import uuid


def _scope(pid):
    entry = next(line[3:] for line in Path(f"/proc/{pid}/cgroup").read_text().splitlines()
                 if line.startswith("0::"))
    return Path("/sys/fs/cgroup") / entry.lstrip("/")


def _exec_worker(parent, name, resident, swap, command):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError("native worker lost its owner before launch")
    scope = _scope("self")
    if (scope.name != name or int((scope/"memory.max").read_text()) != resident
            or int((scope/"memory.swap.max").read_text()) != swap):
        raise RuntimeError("kernel did not apply the requested cgroup limits")
    os.execvp(command[0], command)


class LinuxBoundedProcess:
    """memory.max includes charged file cache. Swap has a separate hard ceiling."""
    def __init__(self, command, env, cwd, stderr_path, total_bytes, resident_bytes, *, combined_output=False):
        if not 0 < resident_bytes <= total_bytes:
            raise ValueError("Linux cgroup limits require 0 < memory <= memory plus swap")
        self.scope_name = "mana_engine-" + uuid.uuid4().hex + ".scope"
        self.scope_env = dict(env)
        self.scope_env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self.scope_env.setdefault("DBUS_SESSION_BUS_ADDRESS",
                                  "unix:path=" + self.scope_env["XDG_RUNTIME_DIR"] + "/bus")
        swap = total_bytes - resident_bytes
        self.resident_limit = resident_bytes
        self.swap_limit = swap
        argv = ["systemd-run", "--user", "--scope", "--collect", "--quiet",
                "--unit=" + self.scope_name, "-p", f"MemoryMax={resident_bytes}",
                "-p", f"MemorySwapMax={swap}", "--", sys.executable, "-I", "-B",
                str(Path(__file__).resolve()), str(os.getpid()), self.scope_name,
                str(resident_bytes), str(swap), *command]
        log = open(stderr_path, "wb")
        try:
            self.process = subprocess.Popen(argv, cwd=cwd, env=self.scope_env, stdin=subprocess.DEVNULL if combined_output else subprocess.PIPE,
                                            stdout=log if combined_output else subprocess.PIPE, stderr=log, encoding="utf-8", bufsize=1)
        except BaseException:
            log.close()
            raise
        self.pid = self.process.pid
        self.stdin, self.stdout, self.stderr = self.process.stdin, self.process.stdout, log

    @property
    def returncode(self):
        return self.process.returncode

    def poll(self):
        return self.process.poll()

    def wait(self, timeout=None):
        return self.process.wait(timeout)

    def _signal_scope(self, sig):
        result = subprocess.run(["systemctl", "--user", "kill", "--signal", sig.name, self.scope_name],
                                env=self.scope_env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if result.returncode and self.poll() is None:
            # Cancellation can race creation of the transient scope.
            self.process.send_signal(sig)

    def kill(self):
        self._signal_scope(signal.SIGKILL)

    def terminate(self):
        self._signal_scope(signal.SIGTERM)

    def query_limits(self):
        return {"backend": "cgroup-v2", "memory_max_bytes": self.resident_limit,
                "memory_swap_max_bytes": self.swap_limit}

    def snapshot(self):
        scope = _scope(self.pid)
        if scope.name != self.scope_name:
            raise RuntimeError("native process is outside its requested cgroup")
        return dict(self.query_limits(), pid=self.pid,
                    memory_current_bytes=int((scope/"memory.current").read_text()),
                    memory_peak_bytes=int((scope/"memory.peak").read_text()),
                    swap_current_bytes=int((scope/"memory.swap.current").read_text()))

    def close(self):
        try:
            self.kill()
            self.wait()
        finally:
            for stream in (self.stdin, self.stdout, self.stderr):
                if stream:
                    stream.close()


if __name__ == "__main__":
    _exec_worker(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
