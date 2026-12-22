"""Read the current CUDA adapter's WDDM process budget; never change it.

The LUID binds CUDA to DXGI without assuming that their device ordinals match.
Interface slots and structures follow the Windows SDK dxgi1_4.h ABI.
"""
import ctypes as c
import os
import uuid


class Luid(c.Structure):
    _fields_ = [('low', c.c_uint32), ('high', c.c_int32)]


class VideoMemory(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in
                ('budget_bytes', 'usage_bytes', 'available_reservation_bytes', 'reservation_bytes')]


def _guid(value):
    return (c.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le)


def _method(pointer, slot, restype, *argtypes):
    table = c.cast(pointer, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(restype, c.c_void_p, *argtypes)(table[slot])


def _check(hr, operation):
    if hr < 0:
        raise OSError('%s failed: 0x%08x' % (operation, hr & 0xffffffff))


def query_budget(device):
    """A same-process snapshot. Unsupported drivers/platforms return a reason."""
    if os.name != 'nt':
        return dict(available=False, reason='not-windows')
    factory, adapter = c.c_void_p(), c.c_void_p()
    try:
        cuda = c.WinDLL('nvcuda.dll')
        get_device = cuda.cuDeviceGet
        get_device.argtypes, get_device.restype = [c.POINTER(c.c_int), c.c_int], c.c_int
        selected = c.c_int()
        if get_device(c.byref(selected), int(device)):
            raise OSError('cuDeviceGet failed; initialize CUDA before querying WDDM')
        get_luid = cuda.cuDeviceGetLuid
        get_luid.argtypes = [c.c_void_p, c.POINTER(c.c_uint), c.c_int]
        get_luid.restype = c.c_int
        luid, mask = Luid(), c.c_uint()
        if get_luid(c.byref(luid), c.byref(mask), selected.value):
            raise OSError('CUDA adapter has no WDDM LUID')
        if not mask.value or mask.value & (mask.value - 1):
            raise OSError('unsupported CUDA adapter node mask')
        node = mask.value.bit_length() - 1
        dxgi = c.WinDLL('dxgi.dll')
        create = dxgi.CreateDXGIFactory1
        create.argtypes, create.restype = [c.c_void_p, c.POINTER(c.c_void_p)], c.c_int32
        _check(create(_guid('1bc6ea02-ef36-464f-bf0c-21ca39e5168a'), c.byref(factory)), 'CreateDXGIFactory1')
        enum = _method(factory, 26, c.c_int32, Luid, c.c_void_p, c.POINTER(c.c_void_p))
        _check(enum(factory, luid, _guid('645967a4-1392-4310-a798-8053ce3e93fd'), c.byref(adapter)),
               'EnumAdapterByLuid')
        query = _method(adapter, 14, c.c_int32, c.c_uint, c.c_int, c.POINTER(VideoMemory))
        local = VideoMemory()
        _check(query(adapter, node, 0, c.byref(local)), 'QueryVideoMemoryInfo')
        if not local.budget_bytes:
            raise OSError('WDDM returned a zero budget')
        return dict(available=True, source='dxgi-local-process', node=node,
                    luid='%08x:%08x' % (luid.high & 0xffffffff, luid.low),
                    **{name: int(getattr(local, name)) for name, _ in VideoMemory._fields_})
    except (OSError, AttributeError, ValueError) as exc:
        return dict(available=False, reason=str(exc))
    finally:
        for pointer in (adapter, factory):
            if pointer.value:
                _method(pointer, 2, c.c_uint32)(pointer)
