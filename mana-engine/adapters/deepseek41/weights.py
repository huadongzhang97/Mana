"""Validated split GGUF directory for DeepSeek V4.1, without weight conversion."""
import hashlib
from collections import Counter
from functools import lru_cache
from pathlib import Path
from mana_engine.adapters.minimax.gguf_weights import read_header
from mana_engine.core.weights import Quantization, TensorLayout, WeightDescriptor, WeightGroup

FORMATS = {0:(1,4,'F32'), 1:(1,2,'F16'), 8:(32,34,'Q8_0'),
           10:(256,84,'Q2_K'), 11:(256,110,'Q3_K'), 12:(256,144,'Q4_K'), 13:(256,176,'Q5_K'),
           14:(256,210,'Q6_K'), 16:(256,66,'IQ2_XXS'), 17:(256,74,'IQ2_XS'),
           18:(256,98,'IQ3_XXS'), 19:(256,50,'IQ1_S'), 20:(32,18,'IQ4_NL'),
           21:(256,110,'IQ3_S'), 22:(256,82,'IQ2_S'), 30:(1,2,'BF16'),
           39:(32,17,'MXFP4')}


@lru_cache(maxsize=128)
def _metadata_only_companion(path, size, modified, changed):
    metadata, _, _ = read_header(path, FORMATS)
    return not any(key.startswith('split.') for key in metadata)


def _weight_shards(directory):
    paths = []
    for path in sorted(directory.glob('*.gguf')):
        # Unsloth ships the optional DSpark draft alongside the target variants.
        if path.name.lower().startswith(('dspark-', 'mtp-', 'mmproj-', 'dflash-', 'eagle3-')):
            continue
        with path.open('rb') as stream:
            prefix = stream.read(16)
        # The first shard of a split model can contain just the metadata too.
        # Only standalone, tensor-free files are auxiliary.
        if prefix == b'GGUF\x03\x00\x00\x00' + bytes(8):
            stat = path.stat()
            if _metadata_only_companion(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns):
                continue
        paths.append(path)
    return paths


def locate_shards(root):
    root = Path(root).resolve()
    selected = None
    if root.is_file():
        if root.suffix.lower() != '.gguf':
            raise ValueError('expected a GGUF shard')
        selected = root
        root = root.parent
    paths = _weight_shards(root)
    if selected is not None and selected not in paths:
        raise ValueError('expected a GGUF weight shard')
    if not paths:
        choices = []
        for directory in root.iterdir():
            if directory.is_dir() and not directory.name.startswith('.') and directory.name.lower() not in (
                    'dspark', 'mtp', 'mmproj', 'eagle3', 'dflash'):
                shards = _weight_shards(directory)
                if shards:
                    choices.append((directory, shards))
        if not choices:
            raise ValueError('no GGUF weight shards found')
        if len(choices) != 1:
            raise ValueError('select one GGUF quantization directory')
        root, paths = choices[0]
    return root, paths


class DeepSeek41Index:
    def __init__(self, root):
        self.root, paths = locate_shards(root)
        self.tensors, self.files, self.meta = {}, {}, None
        digest = hashlib.sha256()
        for i, path in enumerate(paths):
            meta, tensors, sha = read_header(path, FORMATS)
            if meta.get('general.architecture', 'deepseek41' if i else None) != 'deepseek41':
                raise ValueError('expected deepseek41 GGUF; V4 and V4.1 are different architectures')
            if meta.get('split.no',0) != i or meta.get('split.count',1) != len(paths):
                raise ValueError('missing, extra or mixed GGUF shards')
            if self.meta is None:
                self.meta = meta
            elif any(self.meta.get(k) != v for k,v in meta.items() if k.startswith('deepseek41.')):
                raise ValueError('inconsistent DeepSeek V4.1 shard metadata')
            for t in tensors:
                if t.name in self.tensors:
                    raise ValueError('duplicate GGUF tensor: '+t.name)
                self.tensors[t.name] = t
            self.files[path.name] = dict(size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,header_sha256=sha)
            digest.update(path.name.encode()+bytes.fromhex(sha))
        self.first_shard = paths[0]
        self.metadata_sha256 = digest.hexdigest()
        if len(self.tensors) != self.meta.get('split.tensors.count',len(self.tensors)):
            raise ValueError('GGUF split tensor count mismatch')
        self.config = c = {k.split('.',1)[1]:v for k,v in self.meta.items() if k.startswith('deepseek41.')}
        n,h,f = c['expert_count'],c['embedding_length'],c['expert_feed_forward_length']
        layers = c['block_count']
        if not (1 <= c['expert_used_count'] <= n <= 4096 and 1 <= layers <= 256 and h > 0 and f > 0):
            raise ValueError('invalid expert configuration')
        self.groups = {}
        for layer in range(layers):
            layouts = []
            for role,shape in [('gate',(n,f,h)),('up',(n,f,h)),('down',(n,h,f))]:
                t = self.tensors['blk.%d.ffn_%s_exps.weight'%(layer,role)]
                if t.shape != shape:
                    raise ValueError('unsupported expert layout: '+t.name)
                stride = t.nbytes//n
                layouts.append(TensorLayout(role,t.file,t.offset,stride,stride,shape[1:],
                    Quantization('ggml-'+FORMATS[t.qtype][2],str(t.qtype),FORMATS[t.qtype][0])))
            size = sum(x.nbytes for x in layouts)
            self.groups[layer] = WeightGroup('layer.%d.experts'%layer,'expert',layer,n,tuple(layouts),size,size,'swiglu')
        # Every expert/role has its own aligned direct-read buffer. Count the
        # physical allocation, including both ends, rather than tensor bytes.
        self.expert_ram_full_bytes = sum(
            ((t.offset+e*t.stride+t.nbytes+4095)//4096*4096)
            - ((t.offset+e*t.stride)//4096*4096)
            for g in self.groups.values() for t in g.tensors for e in range(g.count))
        self.engram = self.tensors['per_layer_token_embd.weight']
        if self.engram.shape[1] != c['embedding_length_per_layer_input']:
            raise ValueError('Engram row width mismatch')
        primes,offsets = c['ple.head_vocab_sizes'],c['ple.head_offsets']
        heads = (c['ple.ngram_size']-1)*c['ple.heads_per_ngram']*len(c['ple.layers'])
        if not (len(primes)==len(offsets)==heads and all(p>=2 and 0<=o and o+p<=self.engram.shape[0] for p,o in zip(primes,offsets))):
            raise ValueError('invalid Engram bucket geometry')
        if len(c['engram.token_map']) != len(self.meta['tokenizer.ggml.tokens']):
            raise ValueError('Engram token map mismatch')
        self.dense = {k:t for k,t in self.tensors.items() if '_exps.weight' not in k and k!=self.engram.name}

    def descriptor(self):
        return WeightDescriptor('deepseek41',tuple(self.groups.values()))

    def summary(self):
        counts = Counter()
        for t in self.tensors.values():counts[FORMATS[t.qtype][2]]+=t.nbytes
        return dict(architecture='deepseek41',name=self.meta.get('general.name'),
            revision=self.meta.get('general.version'),shards=len(self.files),
            tensors=len(self.tensors),file_bytes=sum(x['size'] for x in self.files.values()),
            expert_bytes=sum(g.count*g.host_bytes for g in self.groups.values()),
            expert_ram_full_bytes=self.expert_ram_full_bytes,
            expert_ram_full_entries=sum(g.count*len(g.tensors) for g in self.groups.values()),
            engram_bytes=self.engram.nbytes,engram_encoding=FORMATS[self.engram.qtype][2],
            dense_encoded_bytes=sum(t.nbytes for t in self.dense.values()),
            selected_expert_bytes_per_token=sum(g.host_bytes*self.config['expert_used_count'] for g in self.groups.values()),
            layers=self.config['block_count'],experts_per_layer=self.config['expert_count'],
            active_experts=self.config['expert_used_count'],model_context_limit=self.config['context_length'],
            runtime_context_validation='short prompts only; long context not validated',
            draft_weights_present=any('dspark' in name or 'nextn' in name for name in self.tensors),
            encodings_bytes=dict(counts),metadata_sha256=self.metadata_sha256)

    def runtime_manifest(self):
        return dict(schema=1,architecture='deepseek41',first_shard=str(self.first_shard),
            metadata_sha256=self.metadata_sha256,files=self.files,
            tensors=[dict(name=t.name,file=str(self.root/t.file),offset=t.offset,bytes=t.nbytes,
                          shape=t.shape,qtype=t.qtype) for t in self.tensors.values()])

