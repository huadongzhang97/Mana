from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import os
import threading
from pathlib import Path

import numpy as np
from concurrent.futures import Future


def cpu_expert(blob, x, hidden, ffn):
    size = hidden * ffn
    gate = blob[:size].reshape(ffn, hidden)
    up = blob[size:2*size].reshape(ffn, hidden)
    down = blob[2*size:].reshape(hidden, ffn)
    g = x @ gate.T
    u = x @ up.T
    # Stable SiLU avoids overflowing exp for a large negative activation.
    sigmoid = np.exp(-np.logaddexp(np.float32(0), -g))
    return ((g * sigmoid) * u) @ down.T


class CudaBackend:
    def __init__(self, hidden, ffn, maximum, path=None):
        self.hidden, self.ffn, self.maximum = hidden, ffn, maximum
        self.dll_dirs = []
        if os.name == "nt":
            cuda = os.environ.get("CUDA_PATH", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9")
            for directory in (Path(cuda) / "bin", project_path("build")):
                if directory.exists():
                    self.dll_dirs.append(os.add_dll_directory(str(directory)))
            path = path or project_path("build") / "mana_engine_cuda.dll"
        else:
            path = path or project_path("build") / "libmana_engine_cuda.so"
        # Under WSL, cuBLAS can find a guest display driver through its RUNPATH.
        # Load the Windows-provided compute driver before opening the backend.
        wsl_driver = Path("/usr/lib/wsl/lib/libcuda.so.1")
        if os.name == "posix" and wsl_driver.is_file():
            self._wsl_driver = ctypes.CDLL(str(wsl_driver), mode=ctypes.RTLD_GLOBAL)
        self.lib = ctypes.CDLL(str(path))
        if not hasattr(self.lib, "mesh_execution_abi") or self.lib.mesh_execution_abi() != 1:
            for handle in self.dll_dirs:
                handle.close()
            self.dll_dirs.clear()
            raise RuntimeError("CUDA backend lacks completion-safe ABI; run python scripts/build_cuda.py")
        p, i, u = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64
        self.lib.mesh_error.restype = ctypes.c_char_p
        self.lib.mesh_create.argtypes = [i, i, i, ctypes.POINTER(p)]
        self.lib.mesh_destroy.argtypes = [p]
        self.lib.mesh_destroy.restype = None
        self.lib.mesh_upload.argtypes = [p, u, ctypes.POINTER(p)]
        self.lib.mesh_free.argtypes = [p]
        self.lib.mesh_eval.argtypes = [p, p, p, i, p]
        self.lib.mesh_scratch_bytes.argtypes = [i, i, i]
        self.lib.mesh_scratch_bytes.restype = u
        self.context = p()
        self.lock = threading.RLock()
        code = self.lib.mesh_create(hidden, ffn, maximum, ctypes.byref(self.context))
        if code:
            self.lib.mesh_destroy(self.context)
            self.context = p()
            self.check(code)
        self.scratch_bytes = self.lib.mesh_scratch_bytes(hidden, ffn, maximum)

    def check(self, code):
        if code:
            raise RuntimeError("CUDA backend (%d): %s" % (code, self.lib.mesh_error().decode("utf-8", "replace")))

    def upload(self, blob):
        if blob.dtype != np.float32 or not blob.flags.c_contiguous or blob.nbytes != 3*self.hidden*self.ffn*4:
            raise ValueError("CUDA expert upload requires the declared contiguous FP32 layout")
        pointer = ctypes.c_void_p()
        with self.lock:
            self.check(self.lib.mesh_upload(blob.ctypes.data, blob.nbytes, ctypes.byref(pointer)))
        return pointer

    def free(self, pointer):
        with self.lock:
            self.check(self.lib.mesh_free(pointer))

    def evaluate(self, pointer, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.hidden or not 1 <= len(x) <= self.maximum:
            raise ValueError("CUDA expert input shape outside configured bounds")
        output = np.empty_like(x)
        with self.lock:
            self.check(self.lib.mesh_eval(self.context, pointer, x.ctypes.data, len(x), output.ctypes.data))
        return output

    def close(self):
        if self.context:
            self.lib.mesh_destroy(self.context)
            self.context = ctypes.c_void_p()
        for handle in self.dll_dirs:
            handle.close()
        self.dll_dirs.clear()


class F32ExpertExecutor:
    """Existing numerical kernels behind the generic completion interface."""
    def __init__(self, cuda=None):
        self.cuda = cuda

    def supports(self, block, device):
        tensors = block.tensors
        if (block.kind != "expert" or block.operation != "swiglu"
                or tuple(t.role for t in tensors) != ("gate", "up", "down")
                or any(t.quantization.method != "none" or t.quantization.storage_dtype != "F32"
                       or t.shape is None or len(t.shape) != 2 for t in tensors)):
            return False
        f, h = tensors[0].shape
        if tensors[1].shape != (f, h) or tensors[2].shape != (h, f):
            return False
        return device == "cpu" or (device == "gpu" and self.cuda is not None
                                    and (self.cuda.hidden, self.cuda.ffn) == (h, f))

    def submit(self, block, value, inputs, device):
        # mesh_eval synchronizes before returning. An asynchronous backend must
        # return a Completion tied to its final device event instead.
        result = Future()
        try:
            f, h = block.tensors[0].shape
            if inputs.ndim != 2 or inputs.shape[1] != h or inputs.dtype != np.float32:
                raise ValueError("expert inputs must have shape [rows, hidden] and FP32 dtype")
            if device == "cpu" and (value.dtype != np.float32 or value.ndim != 1 or value.size != 3*h*f):
                raise ValueError("expert payload does not match described FP32 layout")
            output = self.cuda.evaluate(value, inputs) if device == "gpu" else cpu_expert(value, inputs, h, f)
            result.set_result(output)
        except BaseException as error:
            result.set_exception(error)
        return result
