"""Own subprocess trees. Windows jobs are assigned before the worker receives its payload."""
from mana.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import json
import os
import signal
import subprocess
import sys
import threading
from ctypes import wintypes
from mana.layout import SOURCE_ROOT
from mana_engine.layout import SOURCE_ROOT as MANA_ENGINE_IMPORT_ROOT


_spawn_lock = threading.Lock()


def user_executable(name):
    """In source installs use the active Python. A frozen Mana executable is a launcher."""
    if name == 'python' and not getattr(sys, 'frozen', False):
        return sys.executable
    return name


class ProcessTree:
    def __init__(self, module, payload, stdout, stderr=None, *, keep_stdin=False, memory_limit_bytes=None):
        if memory_limit_bytes is not None and (type(memory_limit_bytes) is not int or memory_limit_bytes < 16*1024*1024):
            raise ValueError('process memory limit must be at least 16 MiB')
        self.memory_limit_bytes = memory_limit_bytes
        self.job = None
        interpreter=sys.executable;environment=None
        # The normal browser worker must use the same Playwright build as setup.
        requires_tools = module in {
            "mana.agent.perception_worker", "mana.agent.svg_worker", "mana.agent.product_worker",
            "mana.agent.terminal_worker", "mana.agent.image_worker",
        }
        bundled_browser = module == "mana.agent.browser_worker" and getattr(sys, "frozen", False)
        if requires_tools or bundled_browser or module == "mana.agent.document_worker":
            local=project_path('.venv-agent-tools')
            executable=local/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
            if (local/'mana-ready.json').is_file() and executable.is_file():
                interpreter=str(executable)
                environment=dict(os.environ,PYTHONNOUSERSITE='1')
                environment.pop('PYTHONPATH',None);environment.pop('PYTHONHOME',None)
            elif not getattr(sys, 'frozen', False) and requires_tools:
                raise ValueError('Independent tools environment missing; run python scripts/setup_agent_tools.py')
        if module == "mana.agent.perception_worker":
            # Limit auxiliary thread pools before importing NumPy, tokenizers or
            # PyTorch. Per-model inference threads are configured by the worker.
            environment = dict(environment if environment is not None else os.environ,
                               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2",
                               MKL_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false")
        # The tools venv has neither distribution installed. Supply both
        # resolved import roots explicitly, including when they live apart.
        # Keep the tools venv's pinned dependencies ahead of workspace site-packages.
        # Isolated mode also excludes the user site and current working directory.
        setup = ("sys.path.extend(roots)" if interpreter != sys.executable else "sys.path[:0]=roots")
        bootstrap = ('import sys,runpy;roots=[sys.argv.pop(1),sys.argv.pop(1)];' + setup +
                     ';runpy.run_module(sys.argv.pop(1),run_name="__main__")')
        argv = [interpreter, '-I', '-u', '-X', 'utf8', '-c', bootstrap,
                str(SOURCE_ROOT), str(MANA_ENGINE_IMPORT_ROOT), module]
        if getattr(sys,'frozen',False) and interpreter==sys.executable:
            argv=[interpreter,'--mana-worker',module]
        bundle = getattr(sys, '_MEIPASS', None)
        external = bundle and interpreter != sys.executable
        if external:
            # The auxiliary interpreter uses its own native dependencies.
            bundle_path = os.path.normcase(os.path.abspath(bundle))
            environment['PATH'] = os.pathsep.join(
                path for path in environment.get('PATH', '').split(os.pathsep)
                if path and not os.path.normcase(os.path.abspath(path)).startswith(bundle_path + os.sep)
                and os.path.normcase(os.path.abspath(path)) != bundle_path)
            if os.name != 'nt':
                library_path = environment.pop('LD_LIBRARY_PATH_ORIG', None)
                if library_path is None:
                    environment.pop('LD_LIBRARY_PATH', None)
                else:
                    environment['LD_LIBRARY_PATH'] = library_path
        with _spawn_lock:
            set_dll_directory = None
            if external and os.name == 'nt':
                set_dll_directory = ctypes.WinDLL('kernel32', use_last_error=True).SetDllDirectoryW
                set_dll_directory.argtypes = [wintypes.LPCWSTR]
                if not set_dll_directory(None):
                    raise ctypes.WinError(ctypes.get_last_error())
            try:
                self.proc = subprocess.Popen(argv,env=environment,
                    cwd=PROJECT_ROOT, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, bufsize=0 if keep_stdin else -1,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), start_new_session=os.name != 'nt')
            finally:
                if set_dll_directory:
                    set_dll_directory(bundle)
        try:
            if os.name == 'nt':
                self._assign_job()
            self.proc.stdin.write((json.dumps(payload, ensure_ascii=False) + '\n').encode('utf-8'))
            if not keep_stdin:self.proc.stdin.close()
        except BaseException:
            self.close()
            raise

    def _assign_job(self):
        k = ctypes.WinDLL('kernel32', use_last_error=True)
        class Basic(ctypes.Structure):
            _fields_ = [('user', ctypes.c_longlong), ('job_user', ctypes.c_longlong),
                ('flags', wintypes.DWORD), ('min_ws', ctypes.c_size_t), ('max_ws', ctypes.c_size_t),
                ('processes', wintypes.DWORD), ('affinity', ctypes.c_size_t),
                ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(str(i), ctypes.c_ulonglong) for i in range(6)]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                ('job_memory', ctypes.c_size_t), ('peak_process', ctypes.c_size_t), ('peak_job', ctypes.c_size_t)]
        k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k.CreateJobObjectW.restype = wintypes.HANDLE
        k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k.CloseHandle.argtypes = [wintypes.HANDLE]
        self.kernel = k
        self.job = k.CreateJobObjectW(None, None)
        if not self.job:
            raise ctypes.WinError(ctypes.get_last_error())
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.memory_limit_bytes is not None:
            limits.basic.flags |= 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
            limits.job_memory = self.memory_limit_bytes
        if not k.SetInformationJobObject(self.job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not k.AssignProcessToJobObject(self.job, wintypes.HANDLE(int(self.proc._handle))):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if os.name == 'nt':
            if self.job:
                self.kernel.CloseHandle(self.job)
                self.job = None
            elif self.proc.poll() is None:
                self.proc.kill()  # No payload was sent before failed assignment.
        else:
            try: os.killpg(self.proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        try: self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
