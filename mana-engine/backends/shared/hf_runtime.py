"""Original safetensors, byte-bounded SSD/RAM/GPU expert storage.

Architecture adapters own mathematical semantics. This module owns file ranges,
encoded cache residence, and execution lifetimes; it never imports checkpoint code.
"""
import hashlib
import json
import math
import re
import struct
import threading
import time
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from pathlib import Path

from mana_engine.core.budget import BudgetManager
from mana_engine.core.weight_runtime import ShardTensor, ShardReader
from mana_engine.core.expert_arena import ExpertArena

WIDTHS = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'I32': 4,
          'U8': 1, 'I8': 1, 'F8_E4M3': 1, 'F8_E8M0': 1}
SUPPORTED = ('gpt_oss', 'mimo_v2', 'glm5_next', 'minimax_m2')


class HFIndex:
    def __init__(self, root):
        self.root = Path(root).resolve()
        raw_config = (self.root/'config.json').read_bytes()
        self.config = json.loads(raw_config)
        self.architecture = self.config['model_type']
        if self.architecture not in SUPPORTED:
            raise ValueError('unsupported native HF architecture: '+self.architecture)
        if self.architecture=='minimax_m2':
            from mana_engine.adapters.minimax.minimax_fp8 import normalized_config
            self.config=normalized_config(self.config)
        self.text_config = self.config.get('text_config', self.config)
        raw_index = (self.root/'model.safetensors.index.json').read_bytes()
        metadata = json.loads(raw_index)
        mapping = metadata['weight_map']
        self.tensors, self.files, self.groups = {}, {}, {}
        digest = hashlib.sha256(raw_config+raw_index)
        for file in sorted(set(mapping.values())):
            path = (self.root/file).resolve()
            if path.parent != self.root:
                raise ValueError('shard must be directly inside model directory')
            size = path.stat().st_size
            with path.open('rb') as stream:
                raw = stream.read(8)
                if len(raw) != 8:
                    raise ValueError('truncated safetensors header')
                length, = struct.unpack('<Q', raw)
                if not 2 <= length <= min(size-8, 64*2**20):
                    raise ValueError('invalid safetensors header length')
                header = stream.read(length)
            digest.update(file.encode()+raw+header)
            ranges = []
            for name, item in json.loads(header).items():
                if name == '__metadata__':
                    continue
                shape, dtype = tuple(item['shape']), item['dtype']
                a, b = item['data_offsets']
                if (dtype not in WIDTHS or any(type(n) is not int or n <= 0 for n in shape)
                        or type(a) is not int or type(b) is not int or a < 0 or b <= a
                        or b-a != math.prod(shape)*WIDTHS[dtype] or b+8+length > size):
                    raise ValueError('invalid tensor: '+name)
                ranges.append((a,b))
                # Some distributed checkpoints retain unindexed auxiliary data.
                if name in mapping:
                    if mapping[name] != file or name in self.tensors:
                        raise ValueError('index/header disagreement: '+name)
                    self.tensors[name] = ShardTensor(file, 8+length+a, b-a, shape, dtype)
            end = 0
            for a,b in sorted(ranges):
                if a != end:
                    raise ValueError('overlap/hole in safetensors payload')
                end = b
            if end+8+length != size:
                raise ValueError('shard payload size disagreement')
            self.files[file] = size
        if set(self.tensors) != set(mapping):
            raise ValueError('missing indexed tensors')
        if self.architecture=='minimax_m2':
            from mana_engine.adapters.minimax.minimax_fp8 import canonical_name
            names={canonical_name(n):t for n,t in self.tensors.items()}
            if len(names)!=len(self.tensors):raise ValueError('MiniMax canonical tensor name collision')
            self.tensors=names
        self.metadata_sha256 = digest.hexdigest()
        layers = self.text_config['num_hidden_layers']
        if self.architecture == 'gpt_oss':
            count = self.text_config['num_local_experts']
            for layer in range(layers):
                prefix = 'model.layers.%d.mlp.experts.' % layer
                source = {n[len(prefix):]: t for n,t in self.tensors.items() if n.startswith(prefix)}
                if len(source) != 6:
                    raise ValueError('expected six GPT-OSS encoded expert tensors')
                for expert in range(count):
                    group = {}
                    for name,t in source.items():
                        if t.shape[0] != count or t.nbytes % count:
                            raise ValueError('invalid fused expert geometry')
                        group[name] = replace(t, offset=t.offset+expert*(t.nbytes//count),
                                              nbytes=t.nbytes//count, shape=t.shape[1:])
                    self.groups[layer,expert] = group
        else:
            pattern = re.compile(r'^(?:model\.|model\.language_model\.)layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$')
            for name,t in self.tensors.items():
                match = pattern.match(name)
                if match and int(match[1]) < layers:
                    self.groups.setdefault((int(match[1]), int(match[2])), {})[match[3]] = t
        if not self.groups:
            raise ValueError('no text experts found')

    def summary(self):
        return dict(architecture=self.architecture, shards=len(self.files), tensors=len(self.tensors),
                    file_bytes=sum(self.files.values()), expert_count=len(self.groups),
                    expert_bytes=sum(t.nbytes for g in self.groups.values() for t in g.values()),
                    model_context_limit=self.text_config['max_position_embeddings'],
                    metadata_sha256=self.metadata_sha256,
                    validation='all indexed shard headers, tensor ranges and file sizes; not payload hashes')

    def descriptor(self):
        from mana_engine.core.weights import Quantization, TensorLayout, WeightGroup, WeightDescriptor
        groups=[]
        for (layer,expert),specs in sorted(self.groups.items()):
            layouts=[]
            for name,t in specs.items():
                if t.dtype in ('U8','I8'):
                    method='ue8m0' if 'scale' in name else 'mxfp4-e2m1'
                elif t.dtype=='F8_E4M3':
                    method='block-fp8-e4m3'
                else:
                    method='none'
                layouts.append(TensorLayout(name,t.file,t.offset,t.nbytes,0,t.shape,Quantization(method,t.dtype)))
            size=sum(t.nbytes for t in specs.values())
            groups.append(WeightGroup('layer.%d.expert.%d'%(layer,expert),'expert',layer,1,tuple(layouts),size,size,self.architecture+'-expert'))
        return WeightDescriptor(self.architecture,tuple(groups))


class HFWeights:
    def __init__(self, index, torch, dense_names, ram, gpu, kv_bytes, workspace=1024*2**20,
                 policy='retained', direct=True, native=True, expert_backend='grouped', host_register_bytes=0,
                 compact_dense=False, cpu_threads=16, cpu_experts=-1, ram_kv_bytes=0,
                 prefill_host_bytes=0,prefill_gpu_bytes=0):
        if expert_backend not in ('serial', 'grouped', 'hybrid'):
            raise ValueError('expert backend must be serial, grouped or hybrid')
        if type(cpu_threads) is not int or cpu_threads < 1:
            raise ValueError('CPU expert threads must be positive')
        if type(cpu_experts) is not int or cpu_experts < -1:
            raise ValueError('CPU expert limit must be -1 or nonnegative')
        if type(host_register_bytes) is not int or host_register_bytes < 0:
            raise ValueError('host registration limit must be nonnegative bytes')
        if type(compact_dense) is not bool:
            raise ValueError('compact dense must be a boolean')
        if any(type(value) is not int or value < 0 for value in (prefill_host_bytes,prefill_gpu_bytes)):
            raise ValueError('prefill workspace must be nonnegative integer bytes')
        self.prefill_host_bytes,self.prefill_gpu_bytes=prefill_host_bytes,prefill_gpu_bytes
        self.index, self.config, self.torch, self.device = index, index.config, torch, torch.device('cuda')
        self.expert_backend = expert_backend
        self.cpu_threads, self.cpu_experts = cpu_threads, cpu_experts
        self.cpu_execution = 'openmp'
        self._cpu_executor = None
        self._cpu_executor_lock = threading.RLock()
        self._cpu_executor_closed = False
        self._hybrid = None
        self.optimized_decode = True
        self.profile_hybrid = False
        self.fused_decode_ops = False
        self.cached_expert_descriptors = False
        self.overlap_shared_expert = False
        self.fused_expert_projection = False
        self.fused_expert_activation = index.architecture not in ('mimo_v2','minimax_m2')
        self.compact_dense = compact_dense
        self.compact_dense_gemv = False
        self.dense, self.reservations, self.pending = {}, [], []
        self.encoded_dense, self._dense_scales = {}, {}
        self._compact_specs, self._compact_sizes = {}, {}
        self.dense_persistent_bytes = self.dense_persistent_saved_bytes = 0
        self.dense_decode_workspace_bytes = 0
        self.host = self.gpu = self.uploader = self.staging = None
        self.reader = ShardReader(index.root, direct)
        self.budget = BudgetManager(ram, gpu, 'encoded expert arenas, persistent dense weights, KV/state and workspace; excludes libraries/driver')
        self.expert_read_bytes = self.upload_bytes = 0
        self.expert_read_seconds = 0.
        self.kernels = None
        if native:
            from mana_engine.backends.shared.hf_quant import HFKernels
            self.kernels = HFKernels(torch)
        dense_names = list(dict.fromkeys(dense_names))
        self.dense_names = set(dense_names)
        stride = (max(sum(t.nbytes for t in g.values()) for g in index.groups.values())+255)//256*256
        try:
            if compact_dense:
                self._plan_compact_dense(dense_names, workspace)
            dense_bytes = sum(self.dense_size(n) for n in dense_names)
            self.dense_persistent_bytes = dense_bytes
            self.dense_persistent_saved_bytes = sum(
                math.prod(index.tensors[n].shape)*2 if index.tensors[n].dtype == 'F8_E4M3'
                else index.tensors[n].nbytes for n in dense_names)-dense_bytes
            if stride>32*2**20:
                raise ValueError('expert exceeds the 32 MiB transfer slot; this checkpoint needs a larger staged uploader')
            for tier,size,label in [('gpu',dense_bytes,'persistent dense weights'), ('gpu',kv_bytes,'KV and recurrent state capacity'),
                                    ('gpu',workspace,'compute workspace'),
                                    ('gpu',self.dense_decode_workspace_bytes,'compact dense decode workspace'),
                                    ('ram',128*2**20,'I/O, pinned staging and CPU expert workspace')]:
                self.reservations.append(self.budget.reserve(tier,size,label))
            if prefill_host_bytes:
                self.reservations.append(self.budget.reserve('ram',prefill_host_bytes,'prefill window metadata'))
            if prefill_gpu_bytes:
                self.reservations.append(self.budget.reserve('gpu',prefill_gpu_bytes,'prefill window live frames'))
            if type(ram_kv_bytes) is not int or ram_kv_bytes < 0:
                raise ValueError('RAM KV reservation must be a nonnegative integer')
            if ram_kv_bytes:
                self.reservations.append(self.budget.reserve('ram',ram_kv_bytes,'RAM latent KV capacity'))
            # Load dense matrices before allocating the remaining expert arena.
            self.staging = torch.empty(64*2**20,dtype=torch.uint8,pin_memory=True)
            for name in dense_names:
                if name in self._compact_specs:
                    self._load_compact_dense(name)
                else:
                    self.tensor(name)
            self.host = ExpertArena(torch,self.budget,'ram',min(self.budget.available('ram'),stride*len(index.groups)),stride,policy)
            self.gpu = ExpertArena(torch,self.budget,'gpu',min(self.budget.available('gpu'),stride*len(index.groups)),stride,policy)
            from mana_engine.core.cuda_upload import StagedUploader
            self.uploader = StagedUploader(torch,self.staging)
            if host_register_bytes:
                self.enable_host_registration(host_register_bytes)
        except BaseException:
            self.close()
            raise

    def dtype(self, name):
        t = self.torch
        return {'BF16':t.bfloat16,'F16':t.float16,'F32':t.float32,'I32':t.int32,'I64':t.int64,
                'U8':t.uint8,'I8':t.int8,'F8_E4M3':t.float8_e4m3fn,'F8_E8M0':t.uint8}[name]

    def scale_name(self, name):
        for suffix in ('_scale_inv','_scale'):
            if name+suffix in self.index.tensors:
                return name+suffix
        return None

    def dense_size(self, name):
        if name in self._compact_sizes:
            return self._compact_sizes[name]
        t = self.index.tensors[name]
        return math.prod(t.shape)*2 if t.dtype == 'F8_E4M3' else t.nbytes

    def _plan_compact_dense(self, names, workspace):
        """Budget original FP8 payloads once, including their persistent scales."""
        charged_scales = set(self.dense_names)
        peak = 0
        for name in names:
            spec = self.index.tensors[name]
            if spec.dtype != 'F8_E4M3':
                continue
            scale_name = self.scale_name(name)
            if scale_name is None:
                raise ValueError('FP8 tensor has no scale: '+name)
            scale = self.index.tensors[scale_name]
            if len(spec.shape) != 2 or scale.dtype != 'F32':
                raise ValueError('compact dense requires a two-dimensional FP8 weight and F32 scales: '+name)
            rows, cols = spec.shape
            parts = 1
            if self.index.architecture == 'mimo_v2' and name.endswith('.self_attn.qkv_proj.weight'):
                from mana_engine.adapters.mimo.mimo import _attention_geometry
                layer = int(re.search(r'layers\.(\d+)\.',name)[1])
                _, heads, kv_heads, dim, vdim = _attention_geometry(self.config, layer)
                if heads % 4 or kv_heads % 4:
                    raise ValueError('MiMo fused checkpoint requires TP4-divisible Q/KV heads')
                part_rows = heads//4*dim+kv_heads//4*(dim+vdim)
                if (rows, cols) != (4*part_rows, self.config['hidden_size']):
                    raise ValueError('unexpected MiMo compact QKV weight geometry')
                parts = 4
            part_rows = rows//parts
            expected_scales = (parts*((part_rows+127)//128), (cols+127)//128)
            if tuple(scale.shape) != expected_scales:
                raise ValueError('compact FP8 scale grid mismatch: '+name)
            decoded = rows*cols*2
            part_elements = part_rows*cols
            # The native decoder allocates BF16 output only. The Torch fallback
            # can hold FP32 weights, expanded scales and product concurrently.
            part_peak = (2*part_elements if self.kernels is not None else
                         8*part_elements+4*((part_rows+127)//128*128)*((cols+127)//128*128))
            decode_peak = part_peak if parts == 1 else max(2*decoded, decoded-decoded//parts+part_peak)
            peak = max(peak, decode_peak)
            self._compact_specs[name] = scale_name
            self._compact_sizes[name] = spec.nbytes
            if scale_name not in charged_scales:
                self._compact_sizes[name] += scale.nbytes
                charged_scales.add(scale_name)
        if peak > workspace:
            raise MemoryError('compact dense decoding needs %d workspace bytes; limit %d' % (peak, workspace))
        self.dense_decode_workspace_bytes = peak

    def _load_compact_dense(self, name):
        if name not in self.encoded_dense:
            scale_name = self._compact_specs[name]
            scale = self._dense_scales.get(scale_name)
            if scale is None:
                scale = self.dense.get(scale_name)
                if scale is None:
                    scale = self.read_tensor(self.index.tensors[scale_name])
                self._dense_scales[scale_name] = scale
            raw = self.read_tensor(self.index.tensors[name])
            self.encoded_dense[name] = raw, scale
        return self.encoded_dense[name]

    def _decode_dense_fp8(self, name, value, scale):
        if self.index.architecture == 'mimo_v2' and name.endswith('.self_attn.qkv_proj.weight'):
            from mana_engine.adapters.mimo.mimo import dequant_qkv
            layer = int(re.search(r'layers\.(\d+)\.',name)[1])
            return dequant_qkv(self.config,layer,value,scale,self.dequant_fp8)
        return self.dequant_fp8(value,scale)

    def read_tensor(self, spec, device='cuda'):
        torch = self.torch
        value = torch.empty(spec.shape,dtype=self.dtype(spec.dtype),device=device)
        if device == 'cpu':
            self.reader.read_into(spec.file,spec.offset,value.view(torch.uint8).numpy())
        else:
            flat = value.view(torch.uint8).reshape(-1)
            for start in range(0,spec.nbytes,self.staging.numel()):
                n = min(self.staging.numel(),spec.nbytes-start)
                self.reader.read_into(spec.file,spec.offset+start,self.staging[:n].numpy())
                flat[start:start+n].copy_(self.staging[:n],non_blocking=True)
                torch.cuda.current_stream().synchronize()
        return value

    def tensor(self, name):
        if name in self._compact_specs:
            value, scale = self._load_compact_dense(name)
            # This temporary follows the same BF16 expansion and F.linear as
            # resident dense weights. Never cache an expanded second copy.
            return self._decode_dense_fp8(name, value, scale)
        if name not in self.dense:
            if name not in self.dense_names:
                raise ValueError('dense tensor was not budgeted: '+name)
            spec = self.index.tensors[name]
            value = self._dense_scales.get(name)
            if value is None:
                value = self.read_tensor(spec)
            if spec.dtype == 'F8_E4M3':
                scale_name = self.scale_name(name)
                if not scale_name:
                    raise ValueError('FP8 tensor has no scale: '+name)
                scale = self.read_tensor(self.index.tensors[scale_name])
                value = self._decode_dense_fp8(name, value, scale)
            self.dense[name] = value
        return self.dense[name]

    def dequant_mxfp4(self, blocks, scales):
        torch = self.torch
        w = blocks.reshape(blocks.shape[0],-1).view(torch.uint8)
        s = scales.reshape(scales.shape[0],-1).view(torch.uint8)
        if self.kernels:
            return self.kernels.dequant(w,s,4)
        codes = torch.stack((w&15,w>>4),dim=-1).reshape(w.shape[0],-1).long()
        table = torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6],device=w.device)
        scale = torch.exp2(s.float()-127).masked_fill(s==255,float('nan')).repeat_interleave(32,dim=-1)
        return (table[codes]*scale).bfloat16()

    def dequant_fp8(self, w, s):
        if w.ndim!=2 or tuple(s.shape)!=((w.shape[0]+127)//128,(w.shape[1]+127)//128):
            raise ValueError('FP8 scale grid mismatch; fused projections need explicit segment decoding')
        if self.kernels:
            return self.kernels.dequant(w,s,8)
        return (w.float()*s.float().repeat_interleave(128,0).repeat_interleave(128,1)[:w.shape[0],:w.shape[1]]).bfloat16()

    def linear(self, x, prefix, weights=None):
        torch = self.torch
        bias = None
        if weights is None:
            name = prefix+'.weight'
            # Keep original FP8->BF16 weight rounding, then accumulate directly
            # in FP32. The warp reduction differs from cuBLAS's reduction order.
            # Bias-bearing and fused TP QKV projections keep their original path.
            if (self.compact_dense_gemv and self.kernels is not None
                    and self.index.architecture == 'glm5_next'
                    and name in self._compact_specs and prefix+'.bias' not in self.index.tensors
                    and x.numel() == x.shape[-1]):
                value, scale = self._load_compact_dense(name)
                return self.kernels.linear(x, value, scale, 8)
            w = self.tensor(name)
            if prefix+'.bias' in self.index.tensors:
                bias = self.tensor(prefix+'.bias')
            # Dense GPT-OSS projections are nn.Linear: bias participates in
            # accumulation. Its expert biases, below, intentionally do not.
            return torch.nn.functional.linear(x.to(w.dtype),w,bias)
        else:
            if prefix+'_blocks' in weights:
                w,s,bits = weights[prefix+'_blocks'],weights[prefix+'_scales'],4
                bias = weights.get(prefix+'_bias')
            else:
                w = weights[prefix+'.weight']
                s = weights.get(prefix+'.weight_scale',weights.get(prefix+'.weight_scale_inv'))
                bits = 4 if w.dtype in (torch.uint8,torch.int8) else 8
                bias = weights.get(prefix+'.bias')
            if s is None:
                y = torch.nn.functional.linear(x.to(w.dtype),w)
            elif self.kernels:
                y = self.kernels.linear(x,w.reshape(w.shape[0],-1),s,bits)
            else:
                decoded = self.dequant_mxfp4(w,s) if bits == 4 else self.dequant_fp8(w,s)
                y = torch.nn.functional.linear(x.to(decoded.dtype),decoded)
        return y+bias if bias is not None else y

    def reap(self, force=False):
        while self.pending and (force or self.pending[0][0].query()):
            event,lease = self.pending[0]
            if force:
                event.synchronize()
            lease.close()
            self.pending.pop(0)

    def enable_host_registration(self, limit_bytes):
        """Pin a bounded prefix in place; no second host weight bank is created.

        Registration grows only over committed arena pages. The existing
        uploader owns host leases until the DMA event completes and unregisters
        pages before the arena is released. Registration cost belongs to the
        request that first touches the pages and is reported separately.
        """
        if type(limit_bytes) is not int or limit_bytes <= 0:
            raise ValueError('host registration requires a positive byte limit')
        if self.uploader.registered is not None:
            if self.uploader.registered.limit != min(limit_bytes, self.host.slots*self.host.stride)//(64*2**20)*(64*2**20):
                raise ValueError('host registration limit is fixed for a loaded store')
            self.uploader.use_registered = True
            return
        from mana_engine.core.cuda_upload import RegisteredPrefix
        self.uploader.registered = RegisteredPrefix(self.torch, self.host, limit_bytes)

    @contextmanager
    def experts(self, layer, expert_ids):
        """Lease the selected experts together for one grouped computation.

        Drain earlier consumers before taking a whole group so even an arena
        with exactly top-k slots cannot deadlock against pending old leases.
        Model routing has already fenced the previous layer at this boundary.
        ExitStack fences all acquired slots on partial-load and kernel errors.
        """
        ids = list(expert_ids)
        if (not ids or any(type(e) is not int for e in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError('grouped experts require distinct integer IDs')
        if len(ids) > self.gpu.slots:
            raise MemoryError('expert group exceeds GPU arena capacity')
        if any((layer, expert) not in self.index.groups for expert in ids):
            raise ValueError('unknown grouped expert')
        self.reap(force=True)
        with ExitStack() as stack:
            yield [stack.enter_context(self.expert(layer, expert)) for expert in ids]

    @contextmanager
    def host_expert(self, layer, expert):
        """Lease original encoded CPU views without making another weight bank."""
        key = int(layer), int(expert)
        self.uploader.reap(max_pending=max(1, self.host.slots-1))
        lease = self._acquire_host(key)
        try:
            yield self._expert_views(lease, self.index.groups[key])
        finally:
            lease.close()

    def _acquire_host(self, key):
        specs = self.index.groups[key]
        def read(host):
            before, started, pos = self.reader.read_bytes, time.perf_counter(), 0
            self.reader.read_packed(specs.values(),host.numpy())
            self.expert_read_bytes += self.reader.read_bytes-before
            self.expert_read_seconds += time.perf_counter()-started
        return self.host.acquire(key, read)

    def _expert_views(self, lease, specs):
        values = lease.value.get('tensors')
        if values is None:
            values, pos = {}, 0
            for name, spec in specs.items():
                values[name] = lease.value['data'][pos:pos+spec.nbytes].view(self.dtype(spec.dtype)).reshape(spec.shape)
                pos += spec.nbytes
            lease.value['tensors'] = values
        if getattr(self, 'cached_expert_descriptors', False):
            # Both wrappers belong to this entry generation. Turning the
            # optimization off returns the legacy dict; eviction drops both.
            from mana_engine.backends.shared.hf_expert_descriptor import CachedExpertPayload
            cached = lease.value.get('cached_tensors')
            if cached is None:
                cached = CachedExpertPayload(values)
                lease.value['cached_tensors'] = cached
            return cached
        return values

    def route_to_host(self, indices, x):
        if self._hybrid is None:
            from mana_engine.backends.shared.hf_hybrid import HybridExperts
            self._hybrid = HybridExperts(self)
        return self._hybrid.route_to_host(indices, x)

    def hybrid_expert_outputs(self, x, layer, expert_ids, gpu_compute, limit=7., *, overlap_work=None):
        if self._hybrid is None:
            from mana_engine.backends.shared.hf_hybrid import HybridExperts
            self._hybrid = HybridExperts(self)
        return self._hybrid.run(x, layer, expert_ids, gpu_compute, limit, overlap_work=overlap_work)

    @contextmanager
    def expert(self, layer, expert):
        key = int(layer),int(expert)
        self.reap()
        # Bounded queued leases: wait only when capacity would otherwise run out.
        if len(self.pending) >= max(1,self.gpu.slots-getattr(self.gpu,'loan_slots',0)-1):
            event,lease = self.pending[0]
            event.synchronize();lease.close();self.pending.pop(0)
        specs = self.index.groups[key]
        total = sum(t.nbytes for t in specs.values())
        def upload(destination):
            self.uploader.reap(max_pending=max(1,self.host.slots-getattr(self.gpu,'loan_slots',0)-1))
            host = self._acquire_host(key)
            transferred = False
            try:
                transferred = self.uploader.copy(destination,host.value['data'],total,host)
                self.upload_bytes += total
            finally:
                if not transferred:
                    host.close()
        compute_stream = self.torch.cuda.current_stream()
        lease = self.gpu.acquire(key,upload)
        try:
            # Views belong to this cache entry/generation. Reusing them on hits
            # avoids rebuilding 6--9 CUDA tensor views per expert without keeping
            # an evicted slot or allocating another byte of weight storage.
            yield self._expert_views(lease, specs)
        finally:
            # A CUDA stream implements the same query/synchronize fence API.
            # Retain ownership first, so Event allocation/record failure cannot
            # lose the lease; successful recording narrows the normal fence.
            pending_index = len(self.pending)
            self.pending.append((compute_stream,lease))
            event = self.torch.cuda.Event()
            event.record(compute_stream)
            self.pending[pending_index] = event,lease

    def retain(self):
        self.reap()
        self.host.retain();self.gpu.retain()

    def stats(self):
        registration = self.uploader.registration_stats()
        return dict(prefill_loan_peak_bytes=getattr(self.gpu,'loan_peak_bytes',0),
                    prefill_boundary_bytes=getattr(self.gpu,'loan_boundary_bytes',0),
                    prefill_loan_restored_bytes=getattr(self.gpu,'loan_restored_bytes',0),
                    expert_backend=self.expert_backend,
                    cpu_threads=self.cpu_threads, cpu_experts=self.cpu_experts,
                    **(self._hybrid.stats() if self._hybrid is not None else dict(
                        hybrid_cpu_experts=0, hybrid_gpu_experts=0, hybrid_cpu_seconds=0., hybrid_cpu_wait_seconds=0.,
                        hybrid_activation_upload_bytes=0, hybrid_activation_download_bytes=0)),
                    compact_dense=self.compact_dense,
                    compact_dense_gemv=self.compact_dense_gemv,
                    dense_persistent_bytes=self.dense_persistent_bytes,
                    dense_persistent_saved_bytes=self.dense_persistent_saved_bytes,
                    dense_decode_workspace_bytes=self.dense_decode_workspace_bytes,
                    prefill_window_gpu_bytes=self.prefill_gpu_bytes,
                    prefill_window_host_bytes=self.prefill_host_bytes,
                    compact_dense_added_workspace_bytes=self.dense_decode_workspace_bytes,
                    dense_net_expert_capacity_bytes=self.dense_persistent_saved_bytes-self.dense_decode_workspace_bytes,
                    expert_read_bytes=self.expert_read_bytes, expert_read_seconds=self.expert_read_seconds,
                    upload_bytes=self.upload_bytes, file_read_bytes=self.reader.read_bytes,file_read_calls=self.reader.calls,merged_read_ranges=self.reader.merged_ranges,
                    upload_staging_seconds=self.uploader.host_copy_seconds,
                    upload_device_seconds=self.uploader.device_seconds,
                    upload_reuse_wait_seconds=self.uploader.reuse_wait_seconds,
                    direct_upload_bytes=registration['direct_upload_bytes_total'],
                    registered_host_bytes=registration['registered_bytes'],
                    host_registration_seconds=registration['register_seconds_total'],
                    host_hits=self.host.cache.hits,host_misses=self.host.cache.misses,
                    gpu_hits=self.gpu.cache.hits,gpu_misses=self.gpu.cache.misses,
                    ram_expert_capacity=self.host.slots*self.host.stride,
                    gpu_expert_capacity=self.gpu.slots*self.gpu.stride,
                    budget=self.budget.snapshot())

    def configure_cpu_execution(self, execution):
        """Select the store-owned CPU backend before any lazy consumer exists."""
        if execution not in ('openmp', 'team'):
            raise ValueError('CPU expert execution must be openmp or team')
        with self._cpu_executor_lock:
            if self._cpu_executor_closed:
                raise RuntimeError('weight store CPU executor is closed')
            if self._cpu_executor is not None and execution != self.cpu_execution:
                raise RuntimeError('CPU execution cannot change after backend creation')
            self.cpu_execution = execution

    def get_cpu_executor(self):
        """Borrow one backend shared by hybrid, native decode and CPU prefill."""
        with self._cpu_executor_lock:
            if self._cpu_executor_closed:
                raise RuntimeError('weight store CPU executor is closed')
            if self._cpu_executor is None:
                from mana_engine.backends.shared.hf_cpu import HFCpuExperts
                options = {} if self.cpu_execution == 'openmp' else {'execution': self.cpu_execution}
                self._cpu_executor = HFCpuExperts(self.torch, threads=self.cpu_threads, **options)
            return self._cpu_executor

    def close(self):
        if self._hybrid is not None:
            self._hybrid.close()
            self._hybrid = None
        self.torch.cuda.synchronize()
        self.reap(True)
        # Native model borrowers must be drained before closing their store.
        # A busy close keeps every encoded weight owner available for retry.
        with self._cpu_executor_lock:
            if self._cpu_executor is not None:
                self._cpu_executor.close()
                self._cpu_executor = None
            self._cpu_executor_closed = True
        if self.uploader:
            self.uploader.close();self.uploader = None
        self.dense.clear()
        self.encoded_dense.clear()
        self._dense_scales.clear()
        self.staging = None
        for name in ('gpu','host'):
            arena = getattr(self,name)
            if arena:
                arena.close();setattr(self,name,None)
        self.reader.close()
        for reservation in self.reservations:
            reservation.close()
