"""Payload-free index for original DeepSeek V4 FP4/FP8 safetensors."""
import hashlib
import json
import math
import struct
from pathlib import Path

from mana_engine.core.weight_runtime import ShardTensor
from mana_engine.core.weights import Quantization, TensorLayout, WeightDescriptor, WeightGroup

WIDTHS = {'BF16': 2, 'F32': 4, 'I64': 8, 'I32': 4, 'I8': 1, 'F8_E8M0': 1, 'F8_E4M3': 1}


class DeepSeekIndex:
    def __init__(self, root):
        self.root = Path(root).resolve()
        config_bytes = (self.root/'config.json').read_bytes()
        self.config = c = json.loads(config_bytes)
        required = dict(model_type='deepseek_v4', expert_dtype='fp4', scoring_func='sqrtsoftplus',
                        hidden_act='silu', attention_bias=False, norm_topk_prob=True, tie_word_embeddings=False)
        for k, v in required.items():
            if c.get(k) != v: raise ValueError('unsupported DeepSeek configuration: '+k)
        if c['quantization_config'] != dict(activation_scheme='dynamic', fmt='e4m3', quant_method='fp8',
                                          scale_fmt='ue8m0', weight_block_size=[128, 128]):
            raise ValueError('expected original block FP8 / MXFP4 checkpoint')
        if (c['hc_mult'] != 4 or c['num_key_value_heads'] != 1 or c['n_shared_experts'] != 1
                or any(r not in (0, 4, 128) for r in c['compress_ratios'])
                or len(c['compress_ratios']) != c['num_hidden_layers']+c['num_nextn_predict_layers']):
            raise ValueError('unsupported DeepSeek attention/hyper-connection geometry')
        raw_index = (self.root/'model.safetensors.index.json').read_bytes()
        idx = json.loads(raw_index)
        mapping = idx['weight_map']
        self.tensors, self.files = {}, {}
        digest = hashlib.sha256(config_bytes+raw_index)
        for file in sorted(set(mapping.values())):
            path = (self.root/file).resolve()
            if self.root not in path.parents or Path(file).name != file:
                raise ValueError('shard escapes model directory')
            size = path.stat().st_size
            with path.open('rb') as stream:
                raw = stream.read(8)
                if len(raw) != 8: raise ValueError('truncated safetensors header')
                length, = struct.unpack('<Q', raw)
                if not 2 <= length <= min(64*2**20, size-8): raise ValueError('invalid header length')
                header = stream.read(length)
            digest.update(file.encode()+raw+header)
            ranges = []
            for name, t in json.loads(header).items():
                if name == '__metadata__': continue
                shape, dtype = tuple(t['shape']), t['dtype']
                a, b = t['data_offsets']
                if (dtype not in WIDTHS or any(type(n) is not int or n <= 0 for n in shape)
                        or type(a) is not int or type(b) is not int or a < 0 or b <= a
                        or b-a != math.prod(shape)*WIDTHS[dtype] or b+8+length > size
                        or mapping.get(name) != file or name in self.tensors):
                    raise ValueError('invalid tensor: '+name)
                self.tensors[name] = ShardTensor(file, 8+length+a, b-a, shape, dtype)
                ranges.append((a,b))
            end = 0
            for a,b in sorted(ranges):
                if a != end: raise ValueError('overlap or hole in safetensors payload')
                end = b
            if end+8+length != size: raise ValueError('file size disagrees with header')
            self.files[file] = dict(size=size, mtime_ns=path.stat().st_mtime_ns)
        if set(self.tensors) != set(mapping): raise ValueError('index/header tensor mismatch')
        if sum(t.nbytes for t in self.tensors.values()) != idx['metadata']['total_size']:
            raise ValueError('checkpoint total_size mismatch')
        self.metadata_sha256 = digest.hexdigest()
        self.groups = {}
        h,f = c['hidden_size'],c['moe_intermediate_size']
        if h%128 or f%128: raise ValueError('quantized matrix geometry must align to 128')
        for layer in range(c['num_hidden_layers']):
            for expert in range(c['n_routed_experts']):
                layouts=[]
                for role,shape in (('w1',(f,h)),('w3',(f,h)),('w2',(h,f))):
                    base='layers.%d.ffn.experts.%d.%s.'%(layer,expert,role)
                    for suffix,expected,dtype in (('weight',(shape[0],shape[1]//2),'I8'),
                                                  ('scale',(shape[0],shape[1]//32),'F8_E8M0')):
                        t=self.tensors[base+suffix]
                        if t.shape!=expected or t.dtype!=dtype: raise ValueError('invalid MXFP4 layout: '+base+suffix)
                        q=Quantization('mxfp4-e2m1' if suffix=='weight' else 'ue8m0',dtype,32)
                        layouts.append(TensorLayout(role+'.'+suffix,t.file,t.offset,t.nbytes,0,
                                                    shape if suffix=='weight' else expected,q))
                n=sum(t.nbytes for t in layouts)
                self.groups[layer,expert]=WeightGroup('layer.%d.expert.%d'%(layer,expert),'expert',layer,1,
                    tuple(layouts),n,n,'deepseek-v4-weighted-clipped-swiglu')
        self.dense={k:v for k,v in self.tensors.items() if '.experts.' not in k and not k.startswith('mtp.')}
        # The executor validates all dense shapes against its meta-device architecture before allocation.

    def descriptor(self):
        return WeightDescriptor('deepseek_v4',tuple(self.groups.values()))

    def summary(self):
        return dict(architecture='deepseek_v4',shards=len(self.files),tensors=len(self.tensors),
                    file_bytes=sum(f['size'] for f in self.files.values()),
                    expert_bytes=sum(g.host_bytes for g in self.groups.values()),
                    dense_text_bytes=sum(t.nbytes for t in self.dense.values()),
                    mtp_bytes=sum(t.nbytes for k,t in self.tensors.items() if k.startswith('mtp.')),
                    layers=self.config['num_hidden_layers'],experts_per_layer=self.config['n_routed_experts'],
                    experts_per_token=self.config['num_experts_per_tok'],metadata_sha256=self.metadata_sha256,
                    validation='all shard headers, sizes, expert geometry; payload hashes not recomputed',
                    scope='text trunk; MTP tensors remain on disk; original FP4/FP8 weight encodings')
