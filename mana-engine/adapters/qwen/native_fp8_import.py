"""Official Qwen FP8 and BF16 storage import for the project GGUF executor.

Expert E4M3 codes and BF16 scales are copied verbatim into 128-value row
blocks. PLE E4M3 codes use MXFP8 blocks with a unit E8M0 scale and an exact
global BF16 multiplier stored separately in metadata.
Dense BF16 tensors use the pinned architecture's documented permutations.
"""
from pathlib import Path
import json,sys,tempfile
import numpy as np
from mana_engine.layout import project_path
from mana_engine.adapters.qwen.fp8_weights import Source,canonical,encode_fp8,ple_scale_bits,exact_scale_bits
from mana_engine.core.gguf_index import NativeGGUFIndex
from mana_engine.backends.shared.native_import import source_binding,receipt_path
from mana_engine.core.download import sha256_file


def _verify_downloaded_shards(source, binding, report=None):
    """Check SHA-256 ETags when the local Hugging Face download included them."""
    receipt_dir=source/'.cache'/'huggingface'/'download'
    verified={}
    for i,(filename,_,_) in enumerate(binding['files']):
        if report: report("source",i,len(binding['files']))
        receipt=receipt_dir/(filename+'.metadata')
        if not receipt.is_file():
            continue
        rows=receipt.read_text(encoding='utf8').splitlines()
        if len(rows)<2:
            raise ValueError('invalid Hugging Face download metadata for '+filename)
        expected=rows[1].lower()
        if len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
            continue
        actual=sha256_file(source/filename)
        if actual!=expected:
            raise ValueError('downloaded shard SHA-256 differs from its Hugging Face metadata: '+filename)
        verified[filename]=actual
    return verified

def _target_shapes(ref, config):
    """Expose original projection shapes for both split and row-packed GGUFs."""
    layers = config['num_hidden_layers']
    shapes = {name: t.shape for name, t in ref.tensors.items()
              if not (name.startswith('blk.') and int(name.split('.')[1]) >= layers)}
    value_dim = config['linear_num_value_heads'] * config['linear_value_head_dim']
    qk = 2 * config['linear_num_key_heads'] * config['linear_key_head_dim']
    rules = [('hc_attn_down_inject', 'hc_attn_down', 'hc_attn_inject', config['hc_lowrank']),
             ('hc_ffn_down_inject', 'hc_ffn_down', 'hc_ffn_inject', config['hc_lowrank']),
             ('attn_qkv_gate', 'attn_qkv', 'attn_gate', qk + value_dim),
             ('ssm_beta_alpha', 'ssm_beta', 'ssm_alpha', config['linear_num_value_heads'])]
    for layer in range(layers):
        for packed, first, second, cut in rules:
            pattern = f'blk.{layer}.{{}}.weight'
            shape = shapes.pop(pattern.format(packed), None)
            if shape is None:continue
            if len(shape)!=2 or not 0 < cut < shape[0]:
                raise ValueError('invalid fused reference projection: '+packed)
            shapes[pattern.format(first)] = (cut, shape[1])
            shapes[pattern.format(second)] = (shape[0]-cut, shape[1])
    return shapes


def _packed_bf16_projection(source, layer, projection, shape):
    experts, rows, columns = shape
    source_name = 'down_proj' if projection == 'down_proj' else 'gate_up_proj'
    name = f'model.language_model.layers.{layer}.mlp.experts.{source_name}'
    if name not in source.index:
        return None
    tensor, dtype = source.raw(name)
    packed_rows = rows if projection == 'down_proj' else 2 * rows
    if dtype != 'BF16' or tensor.shape != (experts, packed_rows, columns):
        raise ValueError('unexpected packed expert shape or precision: ' + name)
    start = rows if projection == 'up_proj' else 0
    return tensor[:, start:start + rows, :]

def prepare(source,output,reference,*,precision='fp8',progress=None):
    source=Path(source).resolve();output=Path(output).resolve()
    from mana_engine.backends.shared.native_import import resolve_import
    if (output/'model.gguf').exists():
        prior=resolve_import(source)
        if prior and Path(prior['output'])==output:
            if prior.get('source_precision','fp8')!=precision:
                raise ValueError('existing import uses a different source precision')
            return prior
        raise FileExistsError('an unbound native model exists at '+str(output))
    output.mkdir(parents=True,exist_ok=True)
    lock=output/'.prepare.lock'
    lock.touch(exist_ok=False)
    try:
        if any(p!=lock for p in output.iterdir()):raise FileExistsError('use an empty output directory')
        with tempfile.TemporaryDirectory(dir=output,prefix='.staging-') as tmp:
            result=_write_model(source,Path(tmp),reference,precision,progress or (lambda *args: None))
            (Path(tmp)/'model.gguf').rename(output/'model.gguf')
        result['output']=str(output)
        receipt=receipt_path(source);receipt.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf8',delete=False,dir=receipt.parent) as f:
            json.dump(result,f,indent=2)
        Path(f.name).replace(receipt)
        return result
    finally:
        lock.unlink()

def _write_model(source,output,reference,precision,report):
    from mana_engine.backends.shared.native_build import model_profile
    from mana_engine.backends.shared.native_import import converter_source
    ref=NativeGGUFIndex(reference)
    model_profile(ref)  # Validate the reference's supported route geometry.
    report("tools",0,0)
    tool_root,revision=converter_source()
    gguf_root=tool_root/'gguf-py'
    sys.path.insert(0,str(gguf_root));import gguf
    gguf.GGML_QUANT_SIZES[44]=(128,130)
    if ref.architecture!='qwen4exp':raise ValueError('Qwen4Exp metadata reference required')
    original=Source(source);binding=source_binding(source)
    config=json.loads((source/'config.json').read_text(encoding='utf8'));text_config=config.get('text_config',config)
    if precision not in ('fp8','bf16') or (config.get('quantization_config',{}).get('quant_method')=='fp8') != (precision=='fp8'):
        raise ValueError('source quantization differs from requested precision')
    fp8 = precision=='fp8'
    layers=text_config['num_hidden_layers'];experts=text_config['num_experts']
    if layers!=ref.config['block_count']-ref.config.get('nextn_predict_layers',0) or text_config['hidden_size']!=ref.config['embedding_length'] or experts!=ref.config['expert_count'] or text_config['num_experts_per_tok']!=ref.config['expert_used_count']:
        raise ValueError('reference geometry differs')
    verified_shards=_verify_downloaded_shards(source,binding,report)
    report("layout",0,0)
    for src_key,ref_key in [('layer_multipliers','layer_multipliers'),('ngram_heads_offsets','head_offsets'),
                            ('ngram_heads_vocab_sizes','head_vocab_sizes')]:
        keys=[k for k in original.index if k.endswith('.ple_embedding.'+src_key)]
        if len(keys)!=1:raise ValueError('missing or ambiguous PLE hash constant: '+src_key)
        constants,dtype=original.raw(keys[0])
        if dtype!='I64' or not np.array_equal(constants.reshape(-1),ref.config['ple.'+ref_key]):
            raise ValueError('PLE routing constants differ from reference: '+src_key)
    shapes=_target_shapes(ref,text_config)
    output.mkdir(parents=True,exist_ok=True)
    writer=gguf.GGUFWriter(str(output/'model.gguf'),'qwen4exp')
    reader=gguf.GGUFReader(str(ref.first_shard),'r')
    for name,field in reader.fields.items():
        if name=='general.architecture' or name.startswith(('GGUF.','split.','quantize.','general.file_type','general.quantization_version','general.name','general.quantized_by','general.repo_url','general.tags')):continue
        if name=='qwen4exp.nextn_predict_layers' or not field.types:continue
        value=field.contents()
        if name=='qwen4exp.block_count':value=layers
        if (name in ('qwen4exp.attention.recurrent_layers','qwen4exp.attention.compress_ratios')
                and isinstance(value,list) and ref.config.get('nextn_predict_layers',0)):
            if len(value)!=ref.config['block_count']:raise ValueError('invalid layer metadata: '+name)
            value=value[:layers]
        writer.add_key_value(name,value,field.types[0],field.types[-1] if len(field.types)>1 else None)
    writer.add_name(ref.meta.get('general.name',source.name)+' original '+precision.upper()+' text weights')
    if fp8:
        writer.add_uint32('mana_engine.fp8_block128.version',1)
        writer.add_uint32('mana_engine.ple_scale_bf16',ple_scale_bits(original))
    tmap=gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN4EXP,layers)
    records=[];dense_path=output/'dense.prepare.bin';dense_bytes=0
    # Materialize only one dense tensor at a time. No original file is modified.
    with dense_path.open('wb') as dense:
        for name in original.index:
            if not (name.startswith('model.language_model.') or name=='lm_head.weight') or '.experts.' in name or '.ple_embedding.' in name or name.endswith('scale_inv'):continue
            raw,dtype=original.raw(name)
            if dtype not in ('BF16','F32'):raise ValueError('unexpected dense precision: '+name)
            for mapped,value,kind in canonical(name,raw,dtype,tmap,text_config):
                value=np.ascontiguousarray(value);qt=gguf.GGMLQuantizationType.BF16 if kind=='BF16' else gguf.GGMLQuantizationType.F32
                if tuple(value.shape)!=shapes.get(mapped):raise ValueError('dense shape/mapping differs: '+mapped)
                writer.add_tensor_info(mapped,value.shape,value.dtype,value.nbytes,raw_dtype=qt)
                records.append(dict(name=mapped,kind='dense',offset=dense_bytes,bytes=value.nbytes));value.tofile(dense);dense_bytes+=value.nbytes
    for layer in range(layers):
        for short,projection in [('gate','gate_proj'),('up','up_proj'),('down','down_proj')]:
            mapped=f'blk.{layer}.ffn_{short}_exps.weight'
            name=f'model.language_model.layers.{layer}.mlp.experts.0.{projection}.weight'
            packed = None if fp8 else _packed_bf16_projection(original,layer,projection,shapes[mapped])
            if packed is None:
                header=original.headers[original.index[name]][0][name];n,k=header['shape']
            else:
                _,n,k=packed.shape
            if (experts,n,k)!=ref.tensors[mapped].shape:raise ValueError('expert reference shape mismatch')
            size=experts*n*(k//128)*130 if fp8 else experts*n*k*2
            writer.add_tensor_info(mapped,(experts,n,k//128*130 if fp8 else k),np.dtype('uint8' if fp8 else 'uint16'),size,raw_dtype=44 if fp8 else gguf.GGMLQuantizationType.BF16)
            records.append(dict(name=mapped,kind='expert',layer=layer,projection=projection,bytes=size,
                                packed_bf16=packed is not None))
    ple=sorted([n for n in original.index if '.ngram_embedding.shard_' in n and n.endswith('.weight')],key=lambda n:int(n.split('.shard_')[1].split('.')[0]))
    rows=0;width=None
    for name in ple:
        h=original.headers[original.index[name]][0][name]
        if h['dtype']!=('F8_E4M3' if fp8 else 'BF16') or h['shape'][1]%32:raise ValueError('unexpected PLE encoding')
        if width is not None and width!=h['shape'][1]:raise ValueError('inconsistent PLE width')
        width=h['shape'][1];rows+=h['shape'][0]
    if not ple or (rows,width)!=ref.engram.shape:raise ValueError('PLE geometry differs')
    size=rows*(width//32)*33 if fp8 else rows*width*2
    writer.add_tensor_info('per_layer_token_embd.weight',(rows,width//32*33 if fp8 else width),np.dtype('uint8' if fp8 else 'uint16'),size,raw_dtype=gguf.GGMLQuantizationType.MXFP8 if fp8 else gguf.GGMLQuantizationType.BF16)
    records.append(dict(name='per_layer_token_embd.weight',kind='ple',bytes=size))
    if {r['name'] for r in records}!=set(shapes):raise ValueError('prepared tensor set differs from target architecture')
    writer.write_header_to_file();writer.write_kv_data_to_file();writer.write_ti_data_to_file();f=writer.fout[0]
    total=sum(r["bytes"] for r in records)
    written=0
    report("packing",0,total)
    with dense_path.open('rb') as dense:
        for record in records:
            writer.write_padding(f,f.tell());begin=f.tell()
            if record['kind']=='dense':
                dense.seek(record['offset']);remaining=record['bytes']
                while remaining:
                    data=dense.read(min(16<<20,remaining))
                    if not data:raise IOError('truncated dense staging')
                    f.write(data);remaining-=len(data)
            elif record.get('packed_bf16'):
                tensor=_packed_bf16_projection(original,record['layer'],record['projection'],shapes[record['name']])
                for expert_matrix in tensor:
                    expert_matrix.tofile(f)
                print('Packed',record['name'],flush=True)
            elif record['kind']=='expert':
                for expert in range(experts):
                    name=f"model.language_model.layers.{record['layer']}.mlp.experts.{expert}.{record['projection']}.weight"
                    raw,kind=original.raw(name)
                    if fp8:
                        scale,scale_kind=original.raw(name+'_scale_inv')
                        if kind!='F8_E4M3':raise ValueError('expert precision differs')
                        encode_fp8(raw,exact_scale_bits(scale,scale_kind)).tofile(f)
                    else:
                        if kind!='BF16' or raw.shape!=shapes[record['name']][1:]:raise ValueError('expert BF16 layout differs')
                        raw.tofile(f)
                print('Packed',record['name'],flush=True)
            else:
                for name in ple:
                    raw,kind=original.raw(name)
                    if not fp8:
                        raw.tofile(f)
                        continue
                    for start in range(0,len(raw),65536):
                        codes=np.asarray(raw[start:start+65536]);packed=np.empty((len(codes),width//32,33),dtype=np.uint8)
                        if np.any((codes&127)==127):raise ValueError('nonfinite PLE code')
                        packed[:,:,0]=127;packed[:,:,1:]=codes.reshape(len(codes),width//32,32)
                        packed.tofile(f)
                    print('Packed',name,flush=True)
            if f.tell()-begin!=record['bytes']:raise RuntimeError('tensor extent mismatch: '+record['name'])
            writer.write_padding(f,record['bytes'])
            written+=record["bytes"]
            report("packing",written,total)
    writer.close()
    report("verifying",0,0)
    if source_binding(source)!=binding:raise RuntimeError('source changed during import')
    index=NativeGGUFIndex(output)
    if any(t.qtype!=(44 if fp8 else 30) for t in index.experts):raise ValueError('expert encoding was not preserved')
    path=output/'model.gguf';st=path.stat()
    result=dict(schema=1,source=binding,source_precision=precision,verified_download_sha256=verified_shards,output=str(output),files=[dict(name=path.name,bytes=st.st_size,mtime_ns=st.st_mtime_ns,sha256=sha256_file(path,lambda n: report("verifying",n,st.st_size)))],
        metadata_sha256=index.metadata_sha256,converter_revision=revision,
        encoding=('verbatim E4M3/BF16 expert codes/scales; PLE E4M3 with exact global BF16 multiplier' if fp8 else 'original BF16 expert and PLE weights'),
        target_requantized=False,quality_scope='storage inversion checked; numerical execution requires separate qualification')
    dense_path.unlink() # Only the newly created, fixed-name staging file.
    return result
