"""Prepare a trained local draft using the pinned, independent GGML graph.

Only the draft is quantized to Q8_0. The target checkpoint is never rewritten.
A draft is optional and can be slower; it must pass target verification.
"""
from pathlib import Path
import hashlib,json,os,subprocess,sys
from mana_engine.layout import project_path
from mana_engine.core.download import sha256_file
from mana_engine.core.gguf_index import NativeGGUFIndex
from mana_engine.backends.deepseek41.runtime import validate_mtp
from mana_engine.backends.shared.native_build import native_build,model_profile

def prepare(source,target,output,python=None):
    source=Path(source).resolve();output=Path(output).resolve()
    config=source/'config.json';index=source/'model.safetensors.index.json'
    if not config.is_file() or not index.is_file():raise ValueError('local official safetensors config and index required')
    from mana_engine.backends.shared.native_import import resolve_import
    if (Path(target)/'model.safetensors.index.json').is_file():
        prepared=resolve_import(target)
        if prepared is None:raise ValueError('prepare the independent native target first')
        target=prepared['output']
    target_index=NativeGGUFIndex(target);arch=target_index.architecture
    if arch not in ('qwen4exp','deepseek4'):raise ValueError('draft preparation currently supports Qwen4Exp and DeepSeek V4')
    build=native_build(model_profile(target_index))
    converter=project_path('build/deepseek41')/('llama.cpp-'+build['source_revision'])/'convert_hf_to_gguf.py'
    if not converter.is_file():raise FileNotFoundError('build the shared product executor to extract the pinned converter')
    python=python or sys.executable
    receipt=output.with_suffix(output.suffix+'.json')
    binding=dict(source_config_sha256=sha256_file(config),source_index_sha256=sha256_file(index),
        target_metadata_sha256=target_index.metadata_sha256,converter_revision=build['source_revision'],
        converter_sha256=sha256_file(converter),draft_quantization='Q8_0',target_requantized=False)
    if output.exists():
        if not receipt.is_file():raise FileExistsError('existing draft has no preparation receipt; choose a new output filename')
        saved=json.loads(receipt.read_text(encoding='utf8'))
        if saved.get('binding')!=binding or saved.get('sha256')!=sha256_file(output):raise ValueError('draft or source binding changed')
        validate_mtp(output,target_index);return saved
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.stem+'.partial.gguf')
    if temporary.exists():raise FileExistsError('unfinished conversion exists: '+str(temporary))
    command=[str(python),'-X','utf8',str(converter),str(source),'--mtp','--outtype','q8_0','--fp8-as-q8','--outfile',str(temporary)]
    env=os.environ.copy();env.update(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8')
    with output.with_suffix('.prepare.log').open('w',encoding='utf8') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    validation=validate_mtp(temporary,target_index)
    digest=sha256_file(temporary);temporary.replace(output)
    result=dict(schema=1,binding=binding,path=str(output),sha256=digest,bytes=output.stat().st_size,
        validation={k:v for k,v in validation.items() if k not in ('path','expert_tensors')},command=command,
        scope='trained draft converted locally; native target verification; speed and batched numerical parity require workload qualification')
    receipt.write_text(json.dumps(result,indent=2),encoding='utf8')
    return result


def bind(target,draft,receipt=None):
    """Record compatibility of an independent draft; never rewrite either model."""
    from mana_engine.backends.shared.native_import import resolve_import
    target=Path(target).resolve();draft=Path(draft).resolve()
    if not draft.is_file() or draft.suffix.lower()!='.gguf':
        raise ValueError('independent draft binding requires a native GGUF file; prepare the trained head first')
    if (target/'model.safetensors.index.json').is_file():
        prepared=resolve_import(target)
        if prepared is None:raise ValueError('prepare the independent target first')
        target=Path(prepared['output'])
    index=NativeGGUFIndex(target);validation=validate_mtp(draft,index);digest=sha256_file(draft)
    key=hashlib.sha256((index.metadata_sha256+digest).encode()).hexdigest()[:24]
    path=Path(receipt).resolve() if receipt else project_path('build/prepared-models/mtp-bindings')/(key+'.json')
    if path.exists() and path.is_dir():path=path/'binding.json'
    result=dict(schema=1,target=str(target),target_metadata_sha256=index.metadata_sha256,draft=str(draft),draft_sha256=digest,validation={k:v for k,v in validation.items() if k!='expert_tensors'},target_rewritten=False)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2),encoding='utf8')
    return dict(result,receipt=str(path))
