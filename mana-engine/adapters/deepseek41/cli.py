from mana_engine.layout import project_path
import json
from pathlib import Path
from mana_engine.core.memory import parse_gib

from mana_engine.layout import model_roots, runtime_path


REVISIONS = ('1214', '1017')
QUANTS = ('UD-IQ1_S', 'UD-IQ2_XXS', 'UD-IQ3_XXS', 'UD-IQ3_S')


def resolve_checkpoint(quant, revision=None):
    """Find Mana downloads, legacy Mana Engine directories or HF quantization folders."""
    roots = model_roots()
    for version in ((revision,) if revision else REVISIONS):
        base = 'DeepSeek-V4.1-Flash-' + version
        for root in roots:
            legacy = root / (base + '-GGUF-' + quant)
            for folder in (root / (base + '-' + quant), legacy / quant, legacy,
                           root / (base + '-GGUF') / quant, root / base / quant):
                if any(p.is_file() and not p.name.lower().startswith('dspark-')
                       for p in folder.glob('*.gguf')):
                    return folder, version
    raise ValueError(f"No DeepSeek V4.1 Flash {revision or '1214 or 1017'} {quant} found. "
                     "Specify --model or configure MANA_ENGINE_MODEL_ROOTS.")


def resolve_dspark(index):
    """Find a matching Q8_0 draft without downloading or enabling it implicitly."""
    version = str(index.meta.get('general.version', ''))
    if version not in REVISIONS:
        raise ValueError("Unknown DSpark revision. Specify --dspark-model explicitly.")
    key = 'DeepSeek-V4.1-Flash-' + version
    filename = 'dspark-' + key + '-Q8_0.gguf'
    for root in dict.fromkeys([index.root, index.root.parent, index.root.parent.parent,
                               *model_roots(), runtime_path('models')]):
        for directory in (root / '.drafts' / key / 'DSpark', root / (key + '-DSpark-Q8_0'),
                          root, root / 'dspark'):
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    raise ValueError(f"No DSpark Q8_0 found for {key}. Download it or specify --dspark-model.")


def add_commands(commands):
    for command in ('deepseek41-inspect','deepseek41-run','deepseek41-chat'):
        p=commands.add_parser(command,help='DeepSeek V4.1 split GGUF native executor')
        source=p.add_mutually_exclusive_group()
        source.add_argument('--model',help='quantization directory or first shard')
        source.add_argument('--revision',choices=REVISIONS,help='select a checkpoint in MANA_ENGINE_MODEL_ROOTS (auto: 1214, then 1017)')
        p.add_argument('--quant',choices=QUANTS,default='UD-IQ1_S',help='quantization for automatic lookup')
        p.add_argument('--output',default=str(project_path('runs/deepseek41-single.json')) if command=='deepseek41-run' else None)
        if command=='deepseek41-inspect':continue
        p.add_argument('--ram-cache-gib','--ram-gib',dest='ram_gib',type=parse_gib,default=None,
            help='expert cache ceiling; automatically shrinks under RAM pressure and falls back to SSD')
        p.add_argument('--gpu-cache-gib',dest='gpu_gib',type=parse_gib,default=None,
            help='expert cache only; dense weights, graph and KV are additional')
        p.add_argument('--expert-execution',choices=('gpu','cpu'),default='gpu')
        p.add_argument('--cpu-experts',type=lambda value:None if value=='auto' else int(value),default=None,help='CPU/GPU split (GGML CPU activation quantization), misses per layer: 0..6; auto uses measured costs when all experts fit RAM')
        p.add_argument('--pinned-ram-gib',type=parse_gib,default=None,help='registered expert RAM budget; auto uses cache capacity, 0 uses staging copies')
        p.add_argument('--expert-preload',choices=('auto','off'),default='auto',help='preload all experts when RAM fits; otherwise keep demand SSD paging')
        p.add_argument('--optimization',choices=('auto','manual'),default='auto',help='auto resolves native routing and CPU execution-cache settings; manual uses explicit environment switches')
        p.add_argument('--cpu-cache-mib',type=int,default=None,help='additional CPU execution layout cache; auto uses up to 8192 MiB when full residency and RAM headroom allow; 0 disables')
        p.add_argument('--cpu-prepare-ms',type=float,default=None,help='soft cache preparation budget per request; auto 100 ms, checked between experts; 0 is unlimited')
        p.add_argument('--ram-headroom-gib',type=float,default=12,help='physical RAM kept available to runtime and other applications')
        p.add_argument('--policy',choices=('retained','lru'),default='retained')
        p.add_argument('--context',type=int,default=1024)
        p.add_argument('--activation-gib',type=float,default=None,help='total live prefill checkpoint limit in GiB')
        p.add_argument('--prefill-schedule',choices=('auto','none','reuse','capacity','layer','fixed-safe','fixed-none','fixed-joint','joint','warm'),default='auto')
        p.add_argument('--chunk',type=int,default=None,help='prefill batch; automatic managed GPU target up to 8192; CPU/draft configurations keep 1024 (512 with a fully GPU-resident draft)')
        p.add_argument('--tokens',type=int,default=16)
        p.add_argument('--cpu-threads',type=int,default=16)
        p.add_argument('--io-threads',type=int,default=8)
        p.add_argument('--storage-adaptation',choices=('off','auto'),default=None)
        p.add_argument('--timeout',type=float,default=600,help='per-stage deadline in seconds')
        p.add_argument('--prompt',default='用中文简短回答：法国的首都是哪里？')
        draft=p.add_mutually_exclusive_group()
        draft.add_argument('--dspark',action='store_true',help='find and enable the matching local DSpark Q8_0')
        draft.add_argument('--dspark-model',help='optional matching V4.1 DSpark GGUF draft')
        p.add_argument('--dspark-gpu-cache-gib',type=float,default=1,help='draft expert GPU cache; 0 keeps the whole draft on GPU')
        p.add_argument('--draft-tokens',type=int,default=1,choices=range(1,6))
        p.add_argument('--thinking',action='store_true')
        p.add_argument('--raw',action='store_true')
        p.add_argument('--no-prefix-cache',action='store_true')


def run_command(args):
    from .weights import DeepSeek41Index
    root, version = (args.model, None) if args.model else resolve_checkpoint(args.quant,args.revision)
    index = DeepSeek41Index(root)
    if version and str(index.meta.get('general.version')) != version:
        raise ValueError('DeepSeek V4.1 GGUF revision does not match the selected directory: '+version)
    if args.command=='deepseek41-inspect':
        result=index.summary();print(json.dumps(result,ensure_ascii=False,indent=2))
        if args.output:
            p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return
    from mana_engine.backends.deepseek41.runtime import DeepSeek41Model
    if args.dspark:
        args.dspark_model = resolve_dspark(index)
    options=dict(prefill_schedule=getattr(args,'prefill_schedule','auto'),
                 activation_gib=getattr(args,'activation_gib',None),optimization=args.optimization,cpu_cache_mib=args.cpu_cache_mib,cpu_prepare_ms=args.cpu_prepare_ms,dspark_gpu_gib=args.dspark_gpu_cache_gib,dspark_model=args.dspark_model,draft_tokens=args.draft_tokens,context=args.context,chunk=args.chunk,ram_gib=args.ram_gib,gpu_gib=args.gpu_gib,
        expert_execution=args.expert_execution,policy=args.policy,cpu_threads=args.cpu_threads,cpu_experts=args.cpu_experts,
        io_threads=args.io_threads,storage_adaptation=getattr(args,'storage_adaptation',None),timeout=args.timeout,ram_headroom_gib=args.ram_headroom_gib,pinned_ram_gib=args.pinned_ram_gib,expert_preload=args.expert_preload)
    with DeepSeek41Model(root,_loaded_index=index,**options) as model:
        print('Adaptive expert RAM cache: %.2f GiB initial / %.2f GiB ceiling; %.2f GiB physical headroom'%(
            model.plan['ram_cache_bytes']/2**30,model.plan['ram_cache_limit_bytes']/2**30,
            model.plan['ram_headroom_bytes']/2**30))
        print('Execution: %s | CPU experts %s | CPU layout cache %.0f MiB | preparation budget %.0f ms/request'%(model.execution['mode'],model.execution['cpu_experts'],model.execution['cpu_execution_cache_bytes']/2**20,model.execution['cpu_prepare_budget_ms']))
        print('Model/graph load %.2f s | expert preload %.2f s (%s)'%(model.ready['model_load_ms']/1000,model.ready['expert_preload']['ms']/1000,model.ready['expert_preload']['status']))
        def generate(prompt,messages=None):
            r=model.generate(prompt,args.tokens,args.thinking,args.raw,messages,not args.no_prefix_cache,
                on_token=lambda text:print(text,end='',flush=True))
            print('\nTTFT %.1f ms | short decode %.2f tok/s | expert reads %.1f MiB'%(
                r['ttft_ms'],r['decode_toks_per_s'],r.get('decode_expert_read_bytes',0)/2**20))
            stats=r['after'];cache=stats['expert_ram']
            print('Expert RAM: %.2f / %.2f GiB | %s'%(
                cache['resident_bytes']/2**30,cache['capacity_bytes']/2**30,stats['expert_storage_mode']))
            if args.output:
                p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
                print('result: '+str(p.resolve()))
            return r
        if args.command=='deepseek41-run':return generate(args.prompt)
        history=[]
        while True:
            try:prompt=input('\nYou> ')
            except (EOFError,KeyboardInterrupt):break
            if prompt.strip() in ('/exit','/quit'):break
            if prompt.strip()=='/clear':history=[];model.clear();continue
            history.append(dict(role='user',content=prompt))
            r=generate(prompt,history)
            history.append(dict(role='assistant',content=r['text']))
