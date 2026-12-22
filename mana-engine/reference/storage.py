"""Aligned expert reads. Direct mode bypasses OS file caching on Windows/Linux."""
import ctypes
import json
import mmap
import os
import threading
from pathlib import Path

import numpy as np

from mana_engine.core.weight_adapters import describe_f32


class ExpertStore:
    def __init__(self, root, direct=True):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "experts.json").read_text(encoding="utf-8"))
        if self.manifest.get("format") not in ("mana_engine-f32-v1", "mana-f32-v1"):
            raise ValueError("unsupported expert store format")
        self.path = self.root / "experts.bin"
        self.h, self.f = self.manifest["hidden"], self.manifest["ffn"]
        self.entries = {tuple(map(int, key.split(":"))): value for key, value in self.manifest["entries"].items()}
        self.descriptor = describe_f32(self.root, self.manifest)
        self.descriptor.validate_files(self.root)
        self.groups = {g.layer: g for g in self.descriptor.groups}
        for info in self.entries.values():
            if info["offset"] % 4096 or info["read_bytes"] % 4096 or info["bytes"] != 3*self.h*self.f*4:
                raise ValueError("invalid expert alignment or dimensions")
            if info["offset"] + info["read_bytes"] > self.path.stat().st_size:
                raise ValueError("truncated expert store")
        self.direct = direct
        self.local = threading.local()
        self.handles = []
        self.lock = threading.Lock()
        self.read_bytes = 0
        self.read_calls = 0
        if direct and os.name == "nt":
            from ctypes import wintypes
            self.kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            self.kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                               ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
            self.kernel.CreateFileW.restype = wintypes.HANDLE
            self.kernel.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                            ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
            self.kernel.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
            self.kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    def _handle(self):
        if hasattr(self.local, "handle"):
            return self.local.handle
        if self.direct and os.name == "nt":
            handle = self.kernel.CreateFileW(str(self.path.resolve()), 0x80000000, 1, None, 3,
                                             0x20000000 | 0x10000000, None)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
        elif self.direct:
            if not hasattr(os, "O_DIRECT") or not hasattr(os, "preadv"):
                raise RuntimeError("direct reads unsupported; explicitly select buffered mode")
            handle = os.open(self.path, os.O_RDONLY | os.O_DIRECT)
        else:
            handle = self.path.open("rb", buffering=0)
        self.local.handle = handle
        with self.lock:
            self.handles.append(handle)
        return handle

    def read(self, key):
        info = self.entries[key]
        n, offset = info["read_bytes"], info["offset"]
        buffer = mmap.mmap(-1, n)
        handle = self._handle()
        try:
            if self.direct and os.name == "nt":
                from ctypes import wintypes
                address = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
                got = wintypes.DWORD()
                if not self.kernel.SetFilePointerEx(handle, offset, None, 0):
                    raise ctypes.WinError(ctypes.get_last_error())
                if not self.kernel.ReadFile(handle, address, n, ctypes.byref(got), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                count = got.value
            elif self.direct:
                count = os.preadv(handle, [buffer], offset)
            else:
                handle.seek(offset)
                count = handle.readinto(buffer)
            if count != n:
                raise IOError("short expert read")
            with self.lock:
                self.read_bytes += n
                self.read_calls += 1
            return np.ndarray((info["bytes"] // 4,), dtype="<f4", buffer=buffer)
        except BaseException:
            buffer.close()
            raise

    def close(self):
        for handle in self.handles:
            if self.direct and os.name == "nt":
                self.kernel.CloseHandle(handle)
            elif self.direct:
                os.close(handle)
            else:
                handle.close()
        self.handles.clear()
