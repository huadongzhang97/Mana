"""CLI for validated non-Qwen GGUF encodings on the shared native pager."""
from mana_engine.layout import project_path
import json
from pathlib import Path
from mana_engine.core.memory import parse_gib

def add_commands(commands):
    tune=commands.add_parser('gguf-calibrate',help='calibrate native settings on paired requests and disjoint held-out inputs')
    tune.add_argument('--spec',required=True)
    tune.add_argument('--output',required=True,help='new directory for observations and validated profile')
    inspect=commands.add_parser('gguf-inspect',help='validate original GGUF tensor ranges and expert geometry')
    inspect.add_argument('--model',required=True)
    p=commands.add_parser('gguf-run',help='native GGUF inference with Mana Engine automatic expert paging')
    p.add_argument('--model',required=True)
    p.add_argument('--prompt',default='用中文简要回答：法国的首都是哪里？')
    p.add_argument('--prompt-file')
    p.add_argument('--tokens',type=int,default=64);p.add_argument('--context',type=int,default=8192)
    p.add_argument('--chunk',type=int,help='prefill batch; automatic per validated architecture when omitted');p.add_argument('--cpu-threads',type=int,default=16)
    p.add_argument('--ram-gib',type=parse_gib);p.add_argument('--gpu-gib',type=parse_gib)
    p.add_argument('--policy',choices=('retained','lru'),default='retained')
    p.add_argument('--storage-adaptation',choices=('off','auto'),default=None)
    p.add_argument('--raw',action='store_true');p.add_argument('--thinking',action='store_true')
    p.add_argument('--output',default=str(project_path('runs/gguf-single.json')))

def run_command(args):
    if args.command=='gguf-calibrate':
        from mana_engine.backends.shared.native_configuration import calibrate
        spec=json.loads(Path(args.spec).read_text(encoding='utf-8-sig'))
        print(json.dumps(calibrate(output=args.output,**spec),ensure_ascii=False,indent=2));return
    from mana_engine.core.gguf_index import NativeGGUFIndex
    if args.command=='gguf-inspect':
        print(json.dumps(NativeGGUFIndex(args.model).summary(),ensure_ascii=False,indent=2));return
    from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
    prompt=Path(args.prompt_file).read_text(encoding='utf-8') if args.prompt_file else args.prompt
    model=NativeGGUFModel(args.model,context=args.context,chunk=args.chunk,ram_gib=args.ram_gib,
        gpu_gib=args.gpu_gib,cpu_threads=args.cpu_threads,policy=args.policy,timeout=7200,storage_adaptation=getattr(args,'storage_adaptation',None))
    try:
        result=model.generate(prompt,tokens=args.tokens,thinking=args.thinking,raw=args.raw,
            prefix_cache=False,on_token=lambda text:print(text,end='',flush=True))
        path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print('\nTTFT %.2f s | decode %.2f tok/s | decode expert reads %.1f MiB'%
            (result['ttft_ms']/1000,result['decode_toks_per_s'] or 0,result.get('decode_expert_read_bytes',0)/2**20))
        print('result: '+str(path.resolve()))
    finally:model.close()
