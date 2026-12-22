"""Lifetime and additive ABI for the complete native GPT token graph.

Mode 0 retains efficient attention; 1 replays a complete token graph; 2 runs
the same candidate attention eagerly in C++ for independent capture checks.
"""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import ctypes
import os
from pathlib import Path


class GptTokenGraph:
    fields = ('mode', 'ready', 'captures', 'replays', 'capture_ns',
              'workspace_bytes', 'warmup_tokens', 'capture_reserved_delta_bytes',
              'owned_tensor_bytes')

    def __init__(self, decoder):
        self.decoder = decoder
        self.library = self.helpers = None
        self.mode = 0
        self._context = None
        self._closed = False
        self.cached = dict.fromkeys(self.fields, 0)
        p, u, i = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_int32
        try:
            self.setter = decoder.dll.gpt_decoder_set_token_graph
            self.query = decoder.dll.gpt_decoder_token_graph_stats
        except AttributeError as exc:
            raise RuntimeError('whole-token graphs require rebuilding scripts/build_hf_decoder.py') from exc
        self.setter.argtypes, self.setter.restype = [p, u, i], i
        self.query.argtypes, self.query.restype = [p, u], i

    def configure(self, mode):
        if type(mode) not in (bool, int) or mode not in (0, 1, 2):
            raise ValueError('native_token_graph must be False, True, or research mode 2')
        d = self.decoder
        context = getattr(d.ctx, 'value', d.ctx)
        if self._closed or not context or d.active:
            raise RuntimeError('token graph configuration requires a live idle decoder')
        mode = int(mode)
        if mode == self.mode and context == self._context:
            return
        if mode and self.library is None:
            path = project_path('build/hf')/(
                'gpt_graph_kernels.dll' if os.name == 'nt' else 'libgpt_graph_kernels.so')
            if not path.is_file():
                raise RuntimeError('whole-token CUDA helpers are missing; run scripts/build_gpt_graph_kernels.py')
            library = ctypes.CDLL(str(path))
            library.gpt_graph_kernels_abi.argtypes = []
            library.gpt_graph_kernels_abi.restype = ctypes.c_int
            if library.gpt_graph_kernels_abi() != 1:
                raise RuntimeError('unsupported whole-token CUDA helper ABI')
            names = ('gpt_graph_embed_phase', 'gpt_graph_kv_write',
                     'gpt_graph_attention', 'gpt_graph_attention_workspace_bytes')
            helpers = (ctypes.c_uint64*len(names))(*(
                ctypes.cast(getattr(library, name), ctypes.c_void_p).value for name in names))
            # Even a rejected configuration can retain native function pointers.
            # Keep the DLL reachable until the decoder context is destroyed.
            self.library, self.helpers = library, helpers
        try:
            d._check(self.setter(d.ctx, self.helpers if mode else None, mode),
                     'gpt_decoder_set_token_graph')
        except BaseException:
            # Native reconfiguration drains/drops the old graph before later
            # allocation can fail. Its mode may now be0, even if our last
            # successful mode was1/2. Never let a cached match skip the retry.
            self._context = None
            raise
        self.mode = mode
        self._context = context
        self.snapshot()

    def snapshot(self):
        d = self.decoder
        if not self._closed and getattr(d.ctx, 'value', d.ctx) and not d.active:
            values = (ctypes.c_uint64*len(self.fields))()
            d._check(self.query(d.ctx, values), 'gpt_decoder_token_graph_stats')
            self.cached = dict(zip(self.fields, map(int, values)))
        return dict(self.cached)

    def close(self):
        if self._closed:
            return
        if getattr(self.decoder.ctx, 'value', self.decoder.ctx):
            raise RuntimeError('destroy the native decoder before releasing token graph helpers')
        self.library = self.helpers = None
        self._context = None
        self._closed = True
