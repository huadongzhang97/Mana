"""Shared, payload-free GGUF geometry for Mana Engine's native expert pager.

Architecture-specific numerical graphs remain owned by the native executor.
This index does not claim that a readable encoding has a validated executor.
"""
import hashlib
from collections import Counter
from pathlib import Path
from mana_engine.adapters.deepseek41.weights import FORMATS as BASE_FORMATS, locate_shards
from mana_engine.adapters.minimax.gguf_weights import read_header

FORMATS = dict(BASE_FORMATS, **{})
FORMATS.update({2:(32,18,'Q4_0'),3:(32,20,'Q4_1'),6:(32,22,'Q5_0'),
    7:(32,24,'Q5_1'),9:(32,36,'Q8_1'),15:(256,292,'Q8_K'),
    23:(256,136,'IQ4_XS'),24:(1,1,'I8'),25:(1,2,'I16'),26:(1,4,'I32'),
    27:(1,8,'I64'),28:(1,8,'F64'),29:(256,56,'IQ1_M'),42:(64,18,'Q2_0'),43:(32,33,'MXFP8'),44:(128,130,'FP8_BLOCK128')})
ARCHITECTURES = {'qwen4exp','deepseek41','deepseek4','gpt-oss','minimax-m2','mimo2','glm5-next'}


class NativeGGUFIndex:
    def __init__(self, root):
        self.root, paths = locate_shards(root)
        self.tensors, self.files, self.meta = {}, {}, None
        digest=hashlib.sha256()
        for i,path in enumerate(paths):
            meta,tensors,sha=read_header(path,FORMATS)
            if self.meta is None:
                self.meta=meta
                self.architecture=meta.get('general.architecture')
                if self.architecture not in ARCHITECTURES:
                    raise ValueError('unsupported native GGUF architecture: '+str(self.architecture))
            if meta.get('general.architecture',self.architecture)!=self.architecture:
                raise ValueError('mixed GGUF architectures')
            if meta.get('split.no',0)!=i or meta.get('split.count',1)!=len(paths):
                raise ValueError('incomplete or mixed GGUF shard set')
            if any(self.meta.get(k)!=v for k,v in meta.items() if k.startswith(self.architecture+'.')):
                raise ValueError('inconsistent architecture metadata')
            for t in tensors:
                if t.name in self.tensors:raise ValueError('duplicate tensor '+t.name)
                self.tensors[t.name]=t
            self.files[path.name]=dict(size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns,header_sha256=sha)
            digest.update(path.name.encode()+bytes.fromhex(sha))
        if len(self.tensors)!=self.meta.get('split.tensors.count',len(self.tensors)):
            raise ValueError('incomplete GGUF tensor set')
        fp8_namespace = None
        if any(t.qtype == 44 for t in self.tensors.values()):
            # The format declaration and the scale must come from the same GGUF producer.
            suffix = '.fp8_block128.version'
            declarations = [key for key in self.meta if key.endswith(suffix) and len(key) > len(suffix)]
            if len(declarations) != 1 or self.meta[declarations[0]] != 1:
                raise ValueError('missing, ambiguous or unsupported FP8 storage version')
            fp8_namespace = declarations[0][:-len(suffix)]
        self.config={k.split('.',1)[1]:v for k,v in self.meta.items() if k.startswith(self.architecture+'.')}
        self.first_shard=paths[0]
        self.metadata_sha256=digest.hexdigest()
        draft_layers = self.config.get('nextn_predict_layers', 0) if self.architecture == 'qwen4exp' else 0
        trunk = self.config['block_count'] - draft_layers if draft_layers else None
        self.target_tensors={k:t for k,t in self.tensors.items() if not (
            trunk is not None and k.startswith('blk.') and int(k.split('.')[1])>=trunk)}
        self.experts=[t for t in self.target_tensors.values() if '_exps.weight' in t.name]
        if not self.experts:raise ValueError('no routed expert weights')
        n=self.config['expert_count']
        for t in self.experts:
            if len(t.shape)!=3 or t.shape[0]!=n or t.nbytes%n:
                raise ValueError('unsupported expert geometry '+t.name)
        if not 1<=self.config['expert_used_count']<=n:
            raise ValueError('invalid expert quota')
        self.engram=self.tensors.get('per_layer_token_embd.weight')
        if self.engram is not None and any(t.qtype==44 for t in self.experts) and not 0<self.meta.get(fp8_namespace + '.ple_scale_bf16',0)<0x7f80:
            raise ValueError('original FP8 PLE table is missing its global BF16 scale; rebuild the prepared native import')
        self.dense={k:t for k,t in self.target_tensors.items() if '_exps.weight' not in k and t!=self.engram}

    def descriptor(self):
        from mana_engine.core.weights import TensorLayout,Quantization,WeightGroup,WeightDescriptor
        groups={}
        for t in self.experts:
            layer=int(t.name.split('.')[1])
            role=t.name.split('.')[2].removeprefix('ffn_').removesuffix('_exps')
            count=t.shape[0];size=t.nbytes//count
            block,_,kind=FORMATS[t.qtype]
            groups.setdefault(layer,[]).append(TensorLayout(role,t.file,t.offset,size,size,t.shape[1:],
                Quantization('ggml-'+kind,str(t.qtype),block)))
        layouts=[]
        for layer,rows in sorted(groups.items()):
            size=sum(r.nbytes for r in rows)
            layouts.append(WeightGroup('layer.%d.experts'%layer,'expert',layer,self.config['expert_count'],
                tuple(rows),size,size,'swiglu'))
        return WeightDescriptor(self.architecture,tuple(layouts))

    def summary(self):
        counts=Counter()
        for t in self.tensors.values():counts[FORMATS[t.qtype][2]]+=t.nbytes
        full=sum(((t.offset+(e+1)*(t.nbytes//t.shape[0])+4095)//4096*4096)-
            ((t.offset+e*(t.nbytes//t.shape[0]))//4096*4096)
            for t in self.experts for e in range(t.shape[0]))
        return dict(architecture=self.architecture,file_bytes=sum(v['size'] for v in self.files.values()),
            expert_bytes=sum(t.nbytes for t in self.experts),expert_ram_full_bytes=full,
            dense_encoded_bytes=sum(t.nbytes for t in self.dense.values()),
            engram_bytes=self.engram.nbytes if self.engram else 0,encodings_bytes=dict(counts),
            model_context_limit=self.config['context_length'],metadata_sha256=self.metadata_sha256)

    def runtime_manifest(self):
        return dict(schema=1,architecture=self.architecture,first_shard=str(self.first_shard),
            metadata_sha256=self.metadata_sha256,files=self.files,
            tensors=[dict(name=t.name,file=str(self.root/t.file),offset=t.offset,bytes=t.nbytes,
                shape=t.shape,qtype=t.qtype) for t in self.target_tensors.values()])
