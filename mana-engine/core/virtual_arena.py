"""Reserve stable host addresses and enable expert slots on demand."""
import ctypes
import mmap
import os


class VirtualArena:
    def __init__(self, size):
        if type(size) is not int or size <= 0:
            raise ValueError('VirtualArena requires a positive byte capacity')
        self.size = size
        self.committed = 0
        if os.name == 'posix':
            self.api = ctypes.CDLL(None, use_errno=True)
            self.api.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                      ctypes.c_int, ctypes.c_int, ctypes.c_long]
            self.api.mmap.restype = ctypes.c_void_p
            self.api.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            self.api.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            self.page_size = mmap.PAGESIZE
            self.address = self.api.mmap(None, size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
            if self.address == ctypes.c_void_p(-1).value:
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))
            self.buffer = (ctypes.c_ubyte * size).from_address(self.address)
            return
        self.api = ctypes.WinDLL('kernel32', use_last_error=True)
        self.api.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
        self.api.VirtualAlloc.restype = ctypes.c_void_p
        self.api.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]
        self.api.VirtualFree.restype = ctypes.c_int
        class Info(ctypes.Structure):
            _fields_ = [('architecture',ctypes.c_ulong),('page_size',ctypes.c_ulong),
                ('minimum',ctypes.c_void_p),('maximum',ctypes.c_void_p),('mask',ctypes.c_size_t),
                ('processors',ctypes.c_ulong),('type',ctypes.c_ulong),('granularity',ctypes.c_ulong),
                ('level',ctypes.c_ushort),('revision',ctypes.c_ushort)]
        info = Info()
        self.api.GetSystemInfo(ctypes.byref(info))
        self.page_size = info.page_size
        self.address = self.api.VirtualAlloc(None, size, 0x2000, 0x04)  # MEM_RESERVE, PAGE_READWRITE
        if not self.address:
            raise ctypes.WinError(ctypes.get_last_error())
        self.buffer = (ctypes.c_ubyte * size).from_address(self.address)

    def commit_through(self, end):
        if not self.address or type(end) is not int or not 0 <= end <= self.size:
            raise ValueError('commit range outside live arena')
        target = (end + self.page_size - 1) // self.page_size * self.page_size
        if target <= self.committed:
            return
        address = self.address + self.committed
        if os.name == 'posix':
            if self.api.mprotect(address, target - self.committed, mmap.PROT_READ | mmap.PROT_WRITE):
                code = ctypes.get_errno()
                raise OSError(code, os.strerror(code))
        elif self.api.VirtualAlloc(address, target - self.committed, 0x1000, 0x04) != address:
            raise ctypes.WinError(ctypes.get_last_error())
        self.committed = target

    def close(self):
        if self.address:
            if os.name == 'posix':
                if self.api.munmap(self.address, self.size):
                    code = ctypes.get_errno()
                    raise OSError(code, os.strerror(code))
            elif not self.api.VirtualFree(self.address, 0, 0x8000):  # MEM_RELEASE
                raise ctypes.WinError(ctypes.get_last_error())
            self.address = None
            self.buffer = None

