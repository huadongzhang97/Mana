"""Original FP8 code/scale packing and pinned Qwen architecture permutations."""
import hashlib,json,re,struct
from pathlib import Path
import numpy as np

def read_header(path):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        return json.loads(f.read(n)),8+n

class Source:
    def __init__(self,path):
        self.path=Path(path)
        self.index=json.loads((self.path/'model.safetensors.index.json').read_text(encoding='utf-8'))['weight_map']
        self.headers={f:read_header(self.path/f) for f in sorted(set(self.index.values()))}
    def fingerprint(self):
        files=[]
        for name in sorted(self.headers):
            stat=(self.path/name).stat()
            files.append((name,stat.st_size,stat.st_mtime_ns))
        content=dict(index=self.index,files=files,
                     config_sha256=hashlib.sha256((self.path/'config.json').read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(content,sort_keys=True).encode()).hexdigest()

    def raw(self,name):
        filename=self.index[name];header,base=self.headers[filename];t=header[name]
        dtypes={'BF16':'<u2','F8_E4M3':'u1','I64':'<i8','F32':'<f4'}
        a,b=t['data_offsets'];dt=np.dtype(dtypes[t['dtype']])
        if b-a!=int(np.prod(t['shape']))*dt.itemsize:raise ValueError('bad tensor extent: '+name)
        return np.memmap(self.path/filename,mode='r',dtype=dt,offset=base+a,shape=tuple(t['shape'])),t['dtype']

def encode_fp8(raw,scale):
    """Invertible code/scale repacking; input shapes [N,K], [N/128,K/128]."""
    if raw.dtype!=np.uint8 or scale.dtype!=np.uint16 or raw.ndim!=2:raise ValueError('bad FP8 storage types')
    n,k=raw.shape
    if n%128 or k%128 or scale.shape!=(n//128,k//128):raise ValueError('bad FP8 block geometry')
    if np.any((raw&127)==127):raise ValueError('non-finite E4M3 weight')
    sf=(scale.astype(np.uint32)<<16).view(np.float32)
    if not np.all(np.isfinite(sf)) or np.any(sf<=0):raise ValueError('invalid FP8 scales')
    out=np.empty((n,k//128,130),dtype=np.uint8)
    out[:,:,:128]=raw.reshape(n,k//128,128)
    expanded=np.repeat(scale,128,axis=0)
    out[:,:,128:]=expanded.copy().view(np.uint8).reshape(n,k//128,2)
    assert np.array_equal(out[:,:,:128].reshape(n,k),raw)
    assert np.array_equal(out[:,:,128:].copy().view('<u2').reshape(n,k//128)[::128],scale)
    return out

def exact_scale_bits(raw, dtype):
    if dtype=='BF16':return raw
    if dtype=='F32':
        bits=np.asarray(raw,dtype='<f4').view('<u4')
        if not np.any(bits & 0xffff):
            return (bits >> 16).astype('<u2')
    raise ValueError('FP8 scale cannot be represented exactly by the native block format')

def reorder_v(x,axis,head_dim,key_heads,value_heads):
    shape=list(x.shape)
    if value_heads % key_heads or shape[axis]!=value_heads*head_dim:
        raise ValueError('linear attention head layout does not match checkpoint')
    new=shape[:axis]+[key_heads,value_heads//key_heads,head_dim]+shape[axis+1:]
    a=x.reshape(new);axes=list(range(a.ndim));axes[axis],axes[axis+1]=axes[axis+1],axes[axis]
    return np.ascontiguousarray(a.transpose(axes).reshape(shape))

def canonical(name,raw,dtype,tmap,config):
    """Pinned llama.cpp Qwen4Exp tensor transformations, using numpy only."""
    key=name.replace('model.language_model.','model.')
    if '.ple_embedding.' in key:return []
    a=np.asarray(raw)
    if 'linear_attn.' in key:
        kh=config['linear_num_key_heads'];vh=config['linear_num_value_heads']
        vd=config['linear_value_head_dim'];qk=2*kh*config['linear_key_head_dim']
        def reorder(x,axis,head_dim):return reorder_v(x,axis,head_dim,kh,vh)
        if '.in_proj_qkv.' in key:
            a=np.concatenate((a[:qk],reorder(a[qk:],0,vd)),axis=0)
        elif '.in_proj_z.' in key:a=reorder(a,0,vd)
        elif '.in_proj_a.' in key or '.in_proj_b.' in key:a=reorder(a,0,1)
        elif key.endswith(('.A_log','.dt_bias')):a=reorder(a[:,None],0,1).reshape(-1)
        elif '.conv1d.' in key:
            a=a.squeeze();a=np.concatenate((a[:qk],reorder(a[qk:],0,vd)),axis=0)
        elif '.out_proj.' in key:a=reorder(a,1,vd)
    if '.indexer.index_qk_proj.weight' in key:
        layer=int(re.search(r'layers\.(\d+)',key)[1])
        split=config['indexer_n_heads']*config['indexer_head_dim']
        return [('blk.%d.indexer.q_proj.weight'%layer,a[:split],dtype),('blk.%d.indexer.k_proj.weight'%layer,a[split:],dtype)]
    def as_float(x):return (x.astype(np.uint32)<<16).view(np.float32) if dtype=='BF16' else x.astype(np.float32)
    if key.endswith('.A_log'):
        a=-np.exp(as_float(a));dtype='F32'
    elif key.endswith('norm.weight') and not key.endswith('linear_attn.norm.weight') or key.endswith(('.ple.norm_key.weight','.ple.norm_query.weight','.ple.norm_conv.weight')):
        a=as_float(a)+np.float32(1);dtype='F32'
    if key.endswith('.dt_bias'):key=key[:-8]+'.dt_proj.bias'
    if 'conv1d' in key or key.endswith('shared_expert_gate.weight'):a=a.squeeze()
    mapped=tmap.get_name(key,try_suffixes=('.weight','.bias'))
    if not mapped:raise ValueError('unmapped tensor '+name)
    return [(mapped,a,dtype)]


def ple_scale_bits(source):
    """Return the exact global BF16 multiplier of the unscaled PLE E4M3 table."""
    names=[n for n in source.index if n.endswith('.ngram_embedding.weight_scale')]
    if len(names)!=1:raise ValueError('expected one PLE global weight scale')
    raw,kind=source.raw(names[0])
    if kind!='BF16' or raw.size!=1:raise ValueError('expected scalar BF16 PLE scale')
    bits=int(raw.reshape(-1)[0]);value=np.array([bits<<16],dtype=np.uint32).view(np.float32)[0]
    if not np.isfinite(value) or value<=0:raise ValueError('invalid PLE scale')
    return bits
