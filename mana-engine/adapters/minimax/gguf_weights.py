"""Header-only GGUF index. Tensor payloads are accessed by bounded range I/O."""
import hashlib
import math
import struct
from dataclasses import dataclass, replace
from pathlib import Path

from mana_engine.core.weights import Quantization, TensorLayout, WeightDescriptor, WeightGroup

# GGML block elements, encoded block bytes. Reject formats without an executor.
FORMATS = {0: (1, 4, 'F32'), 1: (1, 2, 'F16'), 8: (32, 34, 'Q8_0'),
           12: (256, 144, 'Q4_K'), 13: (256, 176, 'Q5_K'), 14: (256, 210, 'Q6_K')}


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    file: str
    offset: int
    shape: tuple  # row-major, reversed from GGUF dimensions
    qtype: int
    nbytes: int

    def rows(self, begin, count):
        if len(self.shape) != 2 or begin < 0 or count <= 0 or begin + count > self.shape[0]:
            raise ValueError('invalid tensor row range')
        stride = self.nbytes // self.shape[0]
        return replace(self, offset=self.offset + begin * stride, shape=(count, self.shape[1]), nbytes=count * stride)


def read_header(path, formats=None):
    """Read metadata and tensor directory without mmap or touching weight data."""
    return _read_header(path, formats, context_only=False)


def model_context_length(path):
    """Read the architecture's context length without parsing the tensor directory."""
    return _read_header(path, None, context_only=True)


def architecture_tag(path):
    """Bounded prefix probe. Full validation still runs on all shards."""
    return _read_header(path, None, context_only=True, architecture_only=True)


def _read_header(path, formats, context_only, architecture_only=False):
    formats = FORMATS if formats is None else formats
    with Path(path).open('rb') as f:
        digest = hashlib.sha256()
        def read(n):
            if n < 0 or n > 64 * 2**20 or f.tell() + n > 128 * 2**20:
                raise ValueError('GGUF header allocation limit exceeded')
            data = f.read(n)
            if len(data) != n:
                raise ValueError('truncated GGUF header')
            digest.update(data)
            return data
        def scalar(fmt):
            return struct.unpack('<' + fmt, read(struct.calcsize('<' + fmt)))[0]
        def string():
            return read(scalar('Q')).decode('utf-8')
        def value(kind, depth=0):
            if kind == 8:
                return string()
            if kind == 9:
                if depth:
                    raise ValueError('nested GGUF arrays unsupported')
                typ, count = scalar('I'), scalar('Q')
                if count > 2_000_000:
                    raise ValueError('GGUF array too large')
                return [value(typ, 1) for _ in range(count)]
            fmts = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
            if kind not in fmts:
                raise ValueError('unknown GGUF metadata type')
            return scalar(fmts[kind])
        if read(4) != b'GGUF' or scalar('I') != 3:
            raise ValueError('expected little-endian GGUF v3')
        count, fields = scalar('Q'), scalar('Q')
        if count > 100000 or fields > 100000:
            raise ValueError('invalid GGUF directory size')
        meta = {}
        for _ in range(fields):
            key = string()
            if key in meta:
                raise ValueError('duplicate GGUF metadata key')
            meta[key] = value(scalar('I'))
            if context_only and 'general.architecture' in meta:
                if architecture_only:
                    return meta['general.architecture']
                length=meta.get(str(meta['general.architecture'])+'.context_length')
                if type(length) is int and length>0:return length
        if context_only:return None
        tensors = []
        for _ in range(count):
            name, ndim = string(), scalar('I')
            if not 1 <= ndim <= 4:
                raise ValueError('invalid GGUF tensor rank')
            dims = tuple(scalar('Q') for _ in range(ndim))
            typ, offset = scalar('I'), scalar('Q')
            if typ not in formats or min(dims) <= 0 or dims[0] % formats[typ][0]:
                raise ValueError('unsupported GGUF encoding or dimensions: %s (type=%s, dims=%s)' % (name,typ,dims))
            block, width, _ = formats[typ]
            tensors.append(GGUFTensor(name, Path(path).name, offset, dims[::-1], typ, math.prod(dims) // block * width))
        alignment = meta.get('general.alignment', 32)
        if type(alignment) is not int or alignment < 1 or alignment > 4096 or alignment & (alignment - 1):
            raise ValueError('invalid GGUF alignment')
        start = (f.tell() + alignment - 1) // alignment * alignment
        size = Path(path).stat().st_size
        end = 0
        for t in sorted(tensors, key=lambda t: t.offset):
            if t.offset % alignment or t.offset < end or start + t.offset + t.nbytes > size:
                raise ValueError('overlapping, misaligned or truncated GGUF tensor: ' + t.name)
            end = t.offset + t.nbytes
        return meta, [replace(t, offset=start + t.offset) for t in tensors], digest.hexdigest()


class MiniMaxIndex:
    def __init__(self, root):
        root = Path(root).resolve()
        if root.is_file():
            root = root.parent
        from mana_engine.adapters.deepseek41.weights import locate_shards
        root, paths = locate_shards(root)
        self.root, self.tensors, self.files = root, {}, {}
        self.meta = None
        digest = hashlib.sha256()
        if not paths:
            raise ValueError('no GGUF shards found')
        for i, path in enumerate(paths):
            m, tensors, sha = read_header(path)
            if m.get('general.architecture', 'minimax-m2' if i else None) != 'minimax-m2':
                raise ValueError('expected minimax-m2 GGUF')
            if m.get('split.no', 0) != i or m.get('split.count', 1) != len(paths):
                raise ValueError('missing, extra or mixed GGUF shards')
            if self.meta is None:
                self.meta = m
            elif any(self.meta.get(k) != v for k, v in m.items() if k.startswith('minimax-m2.')):
                raise ValueError('inconsistent shard architecture metadata')
            for t in tensors:
                if t.name in self.tensors:
                    raise ValueError('duplicate GGUF tensor')
                self.tensors[t.name] = t
            self.files[path.name] = dict(size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns, header_sha256=sha)
            digest.update(path.name.encode() + bytes.fromhex(sha))
        if len(self.tensors) != self.meta.get('split.tensors.count', len(self.tensors)):
            raise ValueError('GGUF split tensor count mismatch')
        self.metadata_sha256 = digest.hexdigest()
        self.config = c = {k.split('.', 1)[1]: v for k,v in self.meta.items() if k.startswith('minimax-m2.')}
        h, f, n = c['embedding_length'], c['expert_feed_forward_length'], c['expert_count']
        if not (1 <= c['expert_used_count'] <= n <= 4096 and 1 <= c['block_count'] <= 256 and h > 0 and f > 0):
            raise ValueError('invalid MiniMax expert configuration')
        self.groups = {}
        for layer in range(c['block_count']):
            layouts = []
            for role, shape in [('gate',(n,f,h)), ('up',(n,f,h)), ('down',(n,h,f))]:
                t = self.tensors['blk.%d.ffn_%s_exps.weight' % (layer, role)]
                if t.shape != shape:
                    raise ValueError('unsupported expert layout: ' + t.name)
                size = t.nbytes // n
                layouts.append(TensorLayout(role, t.file, t.offset, size, size, shape[1:],
                    Quantization('ggml-' + FORMATS[t.qtype][2], str(t.qtype), FORMATS[t.qtype][0])))
            size = sum(t.nbytes for t in layouts)
            self.groups[layer] = WeightGroup('layer.%d.experts' % layer, 'expert', layer, n, tuple(layouts), size, size, 'swiglu')
        self.dense = {k:v for k,v in self.tensors.items() if '_exps.weight' not in k}
        self._validate_dense()

    def _validate_dense(self):
        c = self.config
        h, q, kv, d = c['embedding_length'], c['attention.head_count'], c['attention.head_count_kv'], c['attention.key_length']
        vocab = len(self.meta['tokenizer.ggml.tokens'])
        expected = {'token_embd.weight': (vocab,h), 'output.weight': (vocab,h), 'output_norm.weight': (h,)}
        for l in range(c['block_count']):
            for name, shape in {'attn_q.weight':(q*d,h), 'attn_k.weight':(kv*d,h), 'attn_v.weight':(kv*d,h),
                'attn_output.weight':(h,q*d), 'attn_norm.weight':(h,), 'attn_q_norm.weight':(q*d,),
                'attn_k_norm.weight':(kv*d,), 'ffn_norm.weight':(h,),
                'ffn_gate_inp.weight':(c['expert_count'],h), 'exp_probs_b.bias':(c['expert_count'],)}.items():
                expected['blk.%d.%s' % (l,name)] = shape
        if set(expected) != set(self.dense) or any(self.dense[k].shape != v for k,v in expected.items()):
            raise ValueError('unsupported or missing MiniMax dense tensors')
        if c['expert_gating_func'] != 2 or c['attention.value_length'] != d or q % kv:
            raise ValueError('unsupported MiniMax attention/router configuration')

    def descriptor(self):
        return WeightDescriptor('minimax-m2', tuple(self.groups.values()))

    def summary(self):
        return dict(architecture='minimax-m2', shards=len(self.files), tensors=len(self.tensors),
            file_bytes=sum(x['size'] for x in self.files.values()),
            expert_bytes=sum(g.count*g.host_bytes for g in self.groups.values()),
            selected_expert_bytes_per_token=sum(g.host_bytes*self.config['expert_used_count'] for g in self.groups.values()),
            dense_encoded_bytes=sum(t.nbytes for t in self.dense.values()), metadata_sha256=self.metadata_sha256,
            encodings=sorted({FORMATS[t.qtype][2] for t in self.tensors.values()}), config=self.config)
