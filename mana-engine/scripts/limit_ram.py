"""Windows hard process-commit limit, including Python/library allocations."""
import argparse
import ctypes
import os
import subprocess
import sys
from ctypes import wintypes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mib", type=int, required=True)
    parser.add_argument("--job-mib", type=int, help="optional aggregate commit limit for the complete child process tree")
    parser.add_argument("--working-set-mib", type=int, help="optional hard resident working-set maximum for the immediate child; separate from commit")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if os.name != "nt":
        raise SystemExit("Windows Job Object launcher; on Linux use a memory-limited cgroup")
    if args.mib <= 0 or (args.job_mib is not None and args.job_mib <= 0) or (args.working_set_mib is not None and args.working_set_mib <= 0) or not command:
        parser.error("positive --mib and a command are required")
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    size = ctypes.c_size_t
    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_longlong), ("PerJobUserTimeLimit", ctypes.c_longlong),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", size), ("MaximumWorkingSetSize", size),
                    ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", size),
                    ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
    class IO(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                    "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
    class Limits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", IO), ("ProcessMemoryLimit", size),
                    ("JobMemoryLimit", size), ("PeakProcessMemoryUsed", size), ("PeakJobMemoryUsed", size)]
    class Startup(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("lpReserved", wintypes.LPWSTR), ("lpDesktop", wintypes.LPWSTR),
                    ("lpTitle", wintypes.LPWSTR), *[(n, wintypes.DWORD) for n in ("dwX", "dwY", "dwXSize", "dwYSize",
                    "dwXCountChars", "dwYCountChars", "dwFillAttribute", "dwFlags")],
                    ("wShowWindow", wintypes.WORD), ("cbReserved2", wintypes.WORD), ("lpReserved2", ctypes.c_void_p),
                    ("hStdInput", wintypes.HANDLE), ("hStdOutput", wintypes.HANDLE), ("hStdError", wintypes.HANDLE)]
    class Process(ctypes.Structure):
        _fields_ = [("hProcess", wintypes.HANDLE), ("hThread", wintypes.HANDLE),
                    ("dwProcessId", wintypes.DWORD), ("dwThreadId", wintypes.DWORD)]
    k.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k.CreateJobObjectW.restype = wintypes.HANDLE
    k.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k.CreateProcessW.argtypes = [wintypes.LPCWSTR, wintypes.LPWSTR, ctypes.c_void_p, ctypes.c_void_p, wintypes.BOOL,
                                wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR, ctypes.POINTER(Startup), ctypes.POINTER(Process)]
    for name in ("AssignProcessToJobObject", "TerminateProcess"):
        getattr(k, name).argtypes = [wintypes.HANDLE, wintypes.HANDLE if name.startswith("Assign") else wintypes.UINT]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.GetStdHandle.argtypes = [wintypes.DWORD]
    k.GetStdHandle.restype = wintypes.HANDLE
    k.ResumeThread.argtypes = [wintypes.HANDLE]
    k.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    k.SetConsoleCtrlHandler.argtypes = [ctypes.c_void_p, wintypes.BOOL]
    k.SetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, size, size, wintypes.DWORD]
    k.GetProcessWorkingSetSizeEx.argtypes = [wintypes.HANDLE, ctypes.POINTER(size), ctypes.POINTER(size), ctypes.POINTER(wintypes.DWORD)]
    job = k.CreateJobObjectW(None, None)
    if not job:
        raise ctypes.WinError(ctypes.get_last_error())
    process = Process()
    try:
        # Some parent launchers inherit the Windows ignore-Ctrl+C attribute.
        # Clear it when attached to a console so Python's handler can run.
        k.SetConsoleCtrlHandler(None, False)
        limits = Limits()
        limits.BasicLimitInformation.LimitFlags = 0x100 | 0x2000  # process commit + kill on job close
        limits.ProcessMemoryLimit = args.mib*2**20
        if args.job_mib is not None:
            limits.BasicLimitInformation.LimitFlags |= 0x200  # aggregate job commit
            limits.JobMemoryLimit = args.job_mib*2**20
        if not k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            raise ctypes.WinError(ctypes.get_last_error())
        startup = Startup()
        startup.cb = ctypes.sizeof(startup)
        # Keep the parent's console: CREATE_NO_WINDOW makes inherited console
        # handles silently discard stdout/stderr in an interactive PowerShell.
        # Hide a new console only when the caller does not already have one.
        startup.dwFlags = 0x100 | 0x1  # USESTDHANDLES | USESHOWWINDOW
        startup.wShowWindow = 0  # SW_HIDE
        startup.hStdInput = k.GetStdHandle(-10)
        startup.hStdOutput = k.GetStdHandle(-11)
        startup.hStdError = k.GetStdHandle(-12)
        if not k.CreateProcessW(None, ctypes.create_unicode_buffer(subprocess.list2cmdline(command)),
                                None, None, True, 4, None, None, ctypes.byref(startup), ctypes.byref(process)):
            raise ctypes.WinError(ctypes.get_last_error())
        if not k.AssignProcessToJobObject(job, process.hProcess):
            k.TerminateProcess(process.hProcess, 1)
            raise ctypes.WinError(ctypes.get_last_error())
        if args.working_set_mib is not None:
            ceiling = args.working_set_mib * 2**20
            # A working-set bound limits resident physical pages; commit also
            # includes nonresident allocations and CUDA/driver reservations.
            if not k.SetProcessWorkingSetSizeEx(process.hProcess, 204800, ceiling, 0x2 | 0x4):
                raise ctypes.WinError(ctypes.get_last_error())
            minimum, maximum, flags = size(), size(), wintypes.DWORD()
            if not k.GetProcessWorkingSetSizeEx(process.hProcess, ctypes.byref(minimum), ctypes.byref(maximum), ctypes.byref(flags)):
                raise ctypes.WinError(ctypes.get_last_error())
            if maximum.value > ceiling or not flags.value & 0x4:
                raise RuntimeError('Windows did not enforce the requested working-set maximum')
            print('Child resident working-set hard maximum: %.1f MiB; commit maximum: %d MiB' %
                  (maximum.value/2**20, args.mib), flush=True)
        if k.ResumeThread(process.hThread) == -1:
            k.TerminateProcess(process.hProcess, 1)
            raise ctypes.WinError(ctypes.get_last_error())
        # An infinite ctypes wait delays Python's Ctrl+C handler indefinitely.
        # Periodically return to Python so closing the job can stop its children.
        while True:
            wait_result = k.WaitForSingleObject(process.hProcess, 200)
            if wait_result == 0:
                break
            if wait_result != 0x102:  # WAIT_TIMEOUT
                raise ctypes.WinError(ctypes.get_last_error())
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(process.hProcess, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        if k.QueryInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
            print("Job process commit peak: %.1f MiB (limit %d MiB)" % (limits.PeakProcessMemoryUsed/2**20, args.mib), flush=True)
            if args.job_mib is not None:
                print("Job aggregate commit peak: %.1f MiB (limit %d MiB)" % (limits.PeakJobMemoryUsed/2**20, args.job_mib), flush=True)
        if code.value:
            print("Child exited with code %d (0x%08x); see the child error above. An exit code alone does not establish a memory-limit failure." %
                  (code.value, code.value), file=sys.stderr, flush=True)
        return code.value
    except KeyboardInterrupt:
        print("Interrupted; stopping the limited process tree.", file=sys.stderr, flush=True)
        return 130
    finally:
        for handle in (process.hThread, process.hProcess, job):
            if handle:
                k.CloseHandle(handle)


if __name__ == "__main__":
    raise SystemExit(main())
