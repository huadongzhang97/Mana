"""Shared CLI for native GPT-OSS, MiMo and GLM text inference."""
from mana_engine.layout import native_artifact_path, project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path
from mana_engine.core.memory import parse_gib

from mana_engine.backends.shared.hf_runtime import HFIndex, HFWeights
from mana_engine.core.weight_runtime import load_torch

from mana_engine.layout import model_path
DEFAULTS = {key: model_path(name) for key, name in {
    'gpt-oss': 'gpt-oss-120b-Safetensors-MXFP4',
    'minimax-fp8': 'MiniMax-M2.7-Safetensors-FP8',
    'mimo': 'MiMo-V2.6-Flash-RL-Safetensors-MXFP4-FP8',
    'glm': 'GLM-5.3-Flash-Safetensors-FP8',
}.items()}


def add_commands(commands):
    for family,path in DEFAULTS.items():
        p = commands.add_parser(family+'-inspect',help='validate original HF shard layout without loading weights')
        p.add_argument('--model',default=str(path) if path else None,required=path is None)
        p = commands.add_parser(family+'-run',help='native original-encoding SSD/RAM/GPU text inference')
        p.add_argument('--model',default=str(path) if path else None,required=path is None)
        p.add_argument('--prompt',default='What is the capital of France? Answer briefly.')
        p.add_argument('--raw',action='store_true',help='plain completion without model chat template')
        p.add_argument('--tokens',type=int,default=64)
        p.add_argument('--context',type=int,default=4096)
        p.add_argument('--chunk',type=int,default=None if family=='gpt-oss' else 128)
        p.add_argument('--ram-gib',type=parse_gib,help='managed RAM capacity; default available RAM minus headroom')
        p.add_argument('--gpu-gib',type=parse_gib,help='managed GPU capacity; default free VRAM minus headroom')
        p.add_argument('--policy',choices=('retained','frequency','reuse'),default='retained')
        p.add_argument('--buffered',action='store_true',help='allow OS page-cache instead of direct expert I/O')
        p.add_argument('--reference-kernels',action='store_true',
                       help='Torch references instead of custom encoded GEMV and GLM fused kernels')
        p.add_argument('--expert-backend',choices=('serial','grouped','hybrid'),default=None,
                       help='single-token selected-expert execution; prefill remains chunked')
        p.add_argument('--expert-execution',choices=('baseline','optimized','native'),default=None,
                       help='optimized expert kernels; native adds GPT-OSS device routing and asynchronous C++ CPU dispatch')
        p.add_argument('--decode-execution',choices=('eager','fused','graph','graph-fused','graph-stateful','native'),default=None,
                       help='MiMo/GLM default native with optimized hybrid experts; explicit compatibility modes remain available')
        p.add_argument('--cpu-threads',type=int,default=16,
                       help='native CPU expert workers used by the optional hybrid backend')
        p.add_argument('--cpu-execution',choices=('openmp','team'),default=None,
                       help='CPU expert executor; team supports GPT-OSS, MiMo and GLM hybrid (build_hf_cpu_team.py)')
        p.add_argument('--cpu-experts',type=int,default=-1 if family=='gpt-oss' else None,
                       help='maximum GPU-missing experts on CPU (MiMo native default 7 / GLM 6; -1: all misses)')
        p.add_argument('--host-register-gib',type=parse_gib,default=None,
                       help='existing-arena registration cap; native default auto covers the selected RAM arena; 0 disables')
        if family == 'glm':
            p.add_argument('--glm-kv-placement',choices=('gpu','ram','auto'),default='auto',
                           help='original BF16 latent KV location; auto uses RAM from 256K capacity')
            p.add_argument('--glm-gpu-placement',choices=('fixed','online'),default=None,
                           help='experimental cost-aware GPU expert swaps at native windows')
            p.add_argument('--glm-gpu-interval',type=int,choices=(8,16,32),default=16)
            p.add_argument('--glm-gpu-copy-mib',type=int,default=1024)
            p.add_argument('--glm-dsa-prefill-batch',action=argparse.BooleanOptionalAction,default=True)
        if family != 'gpt-oss':
            p.add_argument('--gpu-placement',choices=('fixed','online'),default=None,help='native-window replacement using ready RAM experts')
            p.add_argument('--gpu-placement-interval',type=int,choices=(8,16,32),default=16)
            p.add_argument('--gpu-placement-copy-mib',type=int,default=1024)
            p.add_argument('--native-cpu-handoff',choices=('worker','persistent'),default=None,
                           help='default persistent with native decode')
            p.add_argument('--native-expert-graph',action=argparse.BooleanOptionalAction,default=None,
                           help='default on with persistent handoff; supports --no-native-expert-graph')
            p.add_argument('--native-deferred-faults',action=argparse.BooleanOptionalAction,default=None,
                           help='default on with persistent handoff; supports --no-native-deferred-faults')
            p.add_argument('--native-copy-engine',action=argparse.BooleanOptionalAction,default=None,
                           help='default DMA uploads with persistent native decoding')
            p.add_argument('--native-fault-group',type=int,default=None,
                           help='native fault checkpoint interval: 0 retains whole-token fallback; GLM default 8 layers')
            p.add_argument('--prefill-window',type=int,default=None,
                           help='default up to 512; explicit windows up to 4096 reserve extra workspace; 0 disables reuse')
            if family == 'glm':
                p.add_argument('--native-wide-graphs',action=argparse.BooleanOptionalAction,default=None,
                               help='default on with GLM native decode; supports --no-native-wide-graphs')
        if family == 'gpt-oss':
            p.add_argument('--prefill-execution',choices=('gpu','hybrid-cpu','native-gpu','native-gpu-eager'),default=None,
                           help='GPU prefill, hybrid CPU, or experimental native batched GPU MoE (eager shares its GEMM math)')
            p.add_argument('--prefill-batch-experts',type=int,choices=(1,2,4,8),default=None,
                           help='maximum experts leased per native prefill batch; shrinks to bounded scratch capacity')
            p.add_argument('--prefill-residency',choices=('existing','tail'),default=None,
                           help='existing cache selection, or layer-balanced retention from prompt tail routes')
            p.add_argument('--prefill-tail-tokens',type=int,default=8,
                           help='past prompt rows used by tail residency; never reads future decode routes')
            p.add_argument('--prefill-reuse',action=argparse.BooleanOptionalAction,default=None,
                           help='reuse experts across 128-row blocks (automatic for native GPU tail prefill)')
            p.add_argument('--prefill-prior',help='optional matching historical expert profile JSON; requires --prefill-reuse')
            p.add_argument('--gpu-placement-profile',help='explicit calibrated online placement options JSON; hardware-specific')
            p.add_argument('--eagle-draft',help='local verified GPT-OSS EAGLE-3 safetensors directory; fully native greedy loop')
            p.add_argument('--eagle-depth',type=int,choices=range(1,8),default=3,help='maximum EAGLE proposal depth (default 3)')
            p.add_argument('--native-token-graph',action=argparse.BooleanOptionalAction,default=None,
                           help='whole-token CUDA graph; default on with native GPT decode; --no-native-token-graph is an explicit ablation')
            p.add_argument('--native-cpu-handoff',choices=('worker','direct','persistent'),default=None,
                           help='GPT native CPU expert handoff (default persistent for native decode); direct/persistent require '
                                '--expert-execution native; persistent requires supported CUDA stream memory '
                                'operations and a fresh native context')
            p.add_argument('--gpu-placement',choices=('fixed','history','online'),default=None,
                           help='fixed residency, request-boundary history, or causal online native-window migration')
            p.add_argument('--gpu-placement-interval',type=int,choices=(8,16,32),default=16,
                           help='online native window output budget; no Python layer loop (default 16)')
            p.add_argument('--gpu-placement-copy-mib',type=int,default=1024,
                           help='maximum encoded expert upload MiB; online shares one generation-total limit across all windows')
        p.add_argument('--compact-dense',action=argparse.BooleanOptionalAction,default=False if family=='gpt-oss' else None,
                       help='keep original FP8 dense weights encoded on GPU and decode temporarily for BF16 linear')
        p.add_argument('--compact-dense-gemv',action=argparse.BooleanOptionalAction,
                       default=False if family=='gpt-oss' else None,
                       help='opt-in GLM single-token GEMV over original FP8 dense weights; changes reduction order and may change generated tokens')
        p.add_argument('--attention-backend',choices=('auto','eager','efficient'),default='auto',
                       help='GPT-OSS/MiMo attention implementation; auto prefers fused CUDA when supported')
        p.add_argument('--repeat',type=int,default=1,help='repeat same request with warm expert cache, reset attention state')
        p.add_argument('--prefix-reuse',action='store_true',help='preserve a safe prefill checkpoint across repeated requests')
        p.add_argument('--pad-tokens',type=int,default=0,help='prepend a deterministic token sequence to test actual long contexts')
        p.add_argument('--output',default=str(project_path('runs/'+family+'-single.json')))


def architecture(index):
    if index.architecture == 'gpt_oss':
        from mana_engine.adapters.gpt_oss import gpt_oss as module
        cls = module.GptOssModel
    elif index.architecture == 'minimax_m2':
        from mana_engine.adapters.minimax import minimax_fp8 as module
        cls = module.MiniMaxFP8Model
    elif index.architecture == 'mimo_v2':
        from mana_engine.adapters.mimo import mimo as module
        cls = module.MiMoModel
    else:
        from mana_engine.adapters.glm import glm_flash as module
        cls = module.GlmFlashModel
    return module,cls


def prompt_template(root):
    config = json.loads((Path(root)/'tokenizer_config.json').read_text(encoding='utf-8'))
    path = Path(root)/'chat_template.jinja'
    source = path.read_text(encoding='utf-8') if path.is_file() else config['chat_template']
    return source, {k:config.get(k) for k in ('bos_token','eos_token','pad_token')}


def render_prompt(root, text, raw=False, messages=None, tools=None, reasoning_effort=None):
    from tokenizers import Tokenizer
    from mana_engine.serving.reasoning import compiled_template, template_controls
    tokenizer = Tokenizer.from_file(str(Path(root)/'tokenizer.json'))
    if raw:
        return tokenizer,tokenizer.encode(text,add_special_tokens=False).ids,text
    source,special = prompt_template(root)
    rendered = compiled_template(source).render(messages=messages or [{'role':'user','content':text}],
                add_generation_prompt=True,tools=tools,**template_controls(reasoning_effort),**special)
    return tokenizer,tokenizer.encode(rendered,add_special_tokens=False).ids,rendered


def configure_decode_execution(store, model, mode):
    """Explicit execution choice; never silently drop requested acceleration."""
    if mode not in ('eager','fused','graph','graph-fused','graph-stateful','native'):
        raise ValueError('unknown decode execution mode: '+str(mode))
    if mode == 'native' and (not hasattr(model, 'native_decoder')
            or getattr(getattr(store,'index',None),'architecture',None) not in ('gpt_oss','mimo_v2','glm5_next','minimax_m2')):
        raise ValueError('this adapter has no complete native decoder')
    if mode == 'graph-stateful' and (not hasattr(model,'stateful_decode_graphs')
            or getattr(getattr(store,'index',None),'architecture',None) != 'glm5_next'):
        raise ValueError('stateful decode graphs currently require GLM')
    fused, graphs = mode in ('fused','graph-fused','graph-stateful','native'), mode in ('graph','graph-fused','graph-stateful','native')
    if graphs and not hasattr(model,'decode_graphs'):
        raise ValueError('this model does not support stateless decode graphs')
    if fused and (not getattr(store.kernels,'has_pointwise_norm',False)
                  or hasattr(model,'_rope') and not getattr(store.kernels,'has_rotary',False)):
        raise ValueError('decode fusion requires rebuilt native HF CUDA kernels: python scripts/build_hf.py')
    store.fused_decode_ops = fused
    if hasattr(model,'decode_graphs'):
        model.decode_graphs = graphs
    if hasattr(model,'stateful_decode_graphs'):
        model.stateful_decode_graphs = mode in ('graph-stateful','native')
    if hasattr(model, 'native_decoder'):
        model.release_native_epoch()
        model.native_decoder = mode == 'native'


def configure_expert_execution(store, mode, model=None):
    if mode not in ('baseline','optimized','native'):
        raise ValueError('unknown expert execution mode: '+str(mode))
    if mode == 'native' and (store.index.architecture != 'gpt_oss' or model is None
                             or getattr(store, 'expert_backend', None) != 'hybrid'
                             or getattr(store, 'cpu_experts', None) != -1):
        raise ValueError('native pipeline requires GPT-OSS, --expert-backend hybrid and --cpu-experts -1')
    enabled = mode != 'baseline'
    if enabled and not getattr(store.kernels,'has_grouped_gated',False):
        raise ValueError('optimized experts require rebuilt native HF CUDA kernels: python scripts/build_hf.py')
    store.cached_expert_descriptors = enabled
    store.fused_expert_projection = enabled
    store.overlap_shared_expert = enabled and store.index.architecture == 'glm5_next'
    if model is not None and hasattr(model, 'native_pipeline'):
        model.release_native_epoch()
        model.native_pipeline = mode == 'native'


def run_command(args, session_handler=None):
    index = HFIndex(args.model)
    if args.command.endswith('-inspect'):
        print(json.dumps(index.summary(),indent=2));return 0
    from mana_engine.core.execution_defaults import resolve_hf
    resolve_hf(args)
    if getattr(args,'compact_dense_gemv',False) and (index.architecture!='glm5_next' or not args.compact_dense or args.reference_kernels):
        raise ValueError('compact dense GEMV requires native GLM compact dense weights')
    if min(args.context,args.tokens,args.chunk,args.repeat)<=0 or args.pad_tokens<0:
        raise ValueError('context, tokens, chunk and repeat must be positive')
    if any(v is not None and v<=0 for v in (args.ram_gib,args.gpu_gib)):
        raise ValueError('explicit budgets must be positive')
    if args.host_register_gib is not None and args.host_register_gib < 0:
        raise ValueError('host registration limit must be nonnegative')
    if not 1 <= args.cpu_threads <= 256 or args.cpu_experts < -1:
        raise ValueError('CPU threads must be 1..256 and CPU experts at least -1')
    if args.expert_backend == 'hybrid' and args.reference_kernels:
        raise ValueError('hybrid expert backend requires native grouped CUDA kernels; '
                         'cannot combine with --reference-kernels')
    execution = getattr(args,'decode_execution','eager')
    expert_execution = getattr(args,'expert_execution','baseline')
    prefill_execution = getattr(args,'prefill_execution','gpu')
    prefill_residency = getattr(args,'prefill_residency','existing')
    prefill_reuse = getattr(args,'prefill_reuse',False)
    prefill_prior = getattr(args,'prefill_prior',None)
    if prefill_prior and not prefill_reuse:
        raise ValueError('--prefill-prior requires --prefill-reuse')
    if prefill_reuse and (index.architecture != 'gpt_oss' or prefill_execution != 'native-gpu' or prefill_residency != 'tail'):
        raise ValueError('--prefill-reuse requires GPT-OSS, --prefill-execution native-gpu and --prefill-residency tail')
    gpu_placement = getattr(args,'gpu_placement','fixed') if getattr(index,'architecture','gpt_oss')=='gpt_oss' else 'fixed'
    placement_interval = getattr(args,'gpu_placement_interval',16)
    eagle_draft = getattr(args,'eagle_draft',None)
    if eagle_draft:
        if index.architecture != 'gpt_oss' or execution != 'native' or gpu_placement != 'fixed':
            raise ValueError('--eagle-draft requires GPT-OSS, --decode-execution native and --gpu-placement fixed')
        if type(getattr(args,'eagle_depth',3)) is not int or not 1 <= getattr(args,'eagle_depth',3) <= 7:
            raise ValueError('EAGLE depth must be 1..7')
        if not (Path(eagle_draft)/'model.safetensors').is_file():
            raise ValueError('EAGLE safetensors checkpoint is missing')
    native_token_graph = getattr(args,'native_token_graph',False)
    native_cpu_handoff = getattr(args,'native_cpu_handoff','worker')
    cpu_execution = getattr(args,'cpu_execution','openmp')
    if cpu_execution not in ('openmp','team'):
        raise ValueError('CPU expert execution must be openmp or team')
    if cpu_execution == 'team' and (args.expert_backend != 'hybrid' or args.reference_kernels):
        raise ValueError('--cpu-execution team requires --expert-backend hybrid with native kernels')
    prefill_batch = getattr(args,'prefill_batch_experts',4)
    if type(prefill_batch) is not int or prefill_batch not in (1,2,4,8):
        raise ValueError('invalid GPT prefill batch configuration')
    if prefill_execution not in ('gpu','hybrid-cpu','native-gpu','native-gpu-eager'):
        raise ValueError('invalid GPT prefill execution')
    if native_cpu_handoff not in ('worker','direct','persistent'):
        raise ValueError('invalid native CPU handoff; choose worker, direct or persistent')
    if native_cpu_handoff != 'worker':
        if index.architecture=='gpt_oss':
            if expert_execution!='native':raise ValueError('GPT native handoff requires --expert-execution native')
        elif index.architecture not in ('mimo_v2','glm5_next','minimax_m2') or execution!='native' or native_cpu_handoff!='persistent':
            raise ValueError('MiMo/GLM persistent handoff requires --decode-execution native')
    expert_graph=getattr(args,'native_expert_graph',False)
    deferred_faults=getattr(args,'native_deferred_faults',False)
    wide_graphs=getattr(args,'native_wide_graphs',False)
    copy_engine=getattr(args,'native_copy_engine',False)
    fault_group=getattr(args,'native_fault_group',0)
    prefill_window=getattr(args,'prefill_window',0)
    if expert_graph and (execution!='native' or native_cpu_handoff!='persistent'):
        raise ValueError('expert graph requires native decode and persistent handoff')
    if deferred_faults and (execution!='native' or native_cpu_handoff!='persistent'):
        raise ValueError('deferred faults require native decode and persistent handoff')
    if copy_engine and (execution!='native' or native_cpu_handoff!='persistent'):
        raise ValueError('copy engine requires native decode and persistent handoff')
    if type(fault_group) is not int or not 0<=fault_group<=128:
        raise ValueError('native fault group must be in 0..128')
    if fault_group and not deferred_faults:
        raise ValueError('native fault group requires deferred faults')
    if wide_graphs and (execution!='native' or index.architecture!='glm5_next'):
        raise ValueError('wide KDA graphs require GLM native decode')
    if prefill_window and (type(prefill_window) is not int or not 2<=args.chunk<=min(prefill_window,1024) or prefill_window>4096
                           or prefill_window%args.chunk or args.reference_kernels):
        raise ValueError('prefill window must be a multiple of native chunk size, at most 4096; chunk at most 1024')
    if (type(native_token_graph) is not bool
            or type(placement_interval) is not int or placement_interval not in (8,16,32)
            or gpu_placement not in ('fixed','history','online')):
        raise ValueError('invalid GPT native graph or GPU placement configuration')
    if native_token_graph and (index.architecture != 'gpt_oss' or execution != 'native'):
        raise ValueError('--native-token-graph requires GPT-OSS and --decode-execution native')
    if (getattr(args,'prefill_tail_tokens',8) < 1
            or getattr(args,'gpu_placement_copy_mib',1024) < 0):
        raise ValueError('prefill tail tokens must be positive and placement copy budget nonnegative')
    if (prefill_execution != 'gpu' or prefill_residency != 'existing' or gpu_placement != 'fixed'):
        if index.architecture != 'gpt_oss' or args.reference_kernels:
            raise ValueError('prefill residency and GPU placement currently require native GPT-OSS weights')
        if prefill_execution == 'hybrid-cpu' and args.expert_backend != 'hybrid':
            raise ValueError('hybrid CPU prefill requires --expert-backend hybrid')
        if gpu_placement in ('history','online') and execution != 'native':
            raise ValueError('history/online GPU placement requires --decode-execution native')
    if execution == 'native' and index.architecture == 'gpt_oss' and (
            expert_execution != 'native' or args.expert_backend != 'hybrid'
            or args.cpu_experts != -1 or args.attention_backend == 'eager'):
        raise ValueError('full native decoding requires GPT-OSS, --expert-execution native, '
                         '--expert-backend hybrid, --cpu-experts -1 and efficient/auto attention')
    if expert_execution != 'baseline' and (args.reference_kernels or args.expert_backend != 'hybrid'):
        raise ValueError('optimized expert execution currently requires --expert-backend hybrid with native kernels')
    if execution == 'native' and index.architecture != 'gpt_oss' and (
            args.expert_backend != 'hybrid' or expert_execution != 'optimized'
            or not 0<=args.cpu_experts<=index.text_config['num_experts_per_tok']
            or (index.architecture in ('mimo_v2','minimax_m2') and args.attention_backend == 'eager')):
        raise ValueError('compiled MiMo/GLM requires optimized hybrid experts, an explicit CPU quota and efficient MiMo attention')
    if expert_execution == 'native' and (index.architecture != 'gpt_oss' or args.cpu_experts != -1):
        raise ValueError('native pipeline requires GPT-OSS and --cpu-experts -1')
    if execution != 'eager' and args.reference_kernels:
        raise ValueError('accelerated decode execution requires native CUDA kernels')
    if execution == 'graph-stateful' and index.architecture != 'glm5_next':
        raise ValueError('stateful decode graphs currently require GLM')
    if execution in ('graph','graph-fused','graph-stateful') and index.architecture not in ('gpt_oss','mimo_v2','glm5_next','minimax_m2'):
        raise ValueError('this model does not support stateless decode graphs')
    if args.context>index.text_config['max_position_embeddings']:
        raise ValueError('requested context exceeds checkpoint configuration')
    if args.expert_backend == 'hybrid':
        # Process-local default, before either Torch or the CPU DLL initializes
        # its OpenMP runtime. An explicit user policy (including ACTIVE) wins.
        os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
    torch = load_torch();torch.set_num_threads(8)
    if args.expert_backend == 'hybrid':
        from mana_engine.backends.shared.hf_cpu import HFCpuExperts
        # Fail ISA/DLL/ABI checks before GPU capacity queries or weight loading.
        # Construction has no tensor allocation or OpenMP team; the lazy
        # executor can cheaply construct its own wrapper over the same DLL.
        options = {} if cpu_execution == 'openmp' else {'execution': cpu_execution}
        cpu_probe = HFCpuExperts(torch, threads=args.cpu_threads, **options)
        # Explicit team preflight creates no workers; release its DLL ownership
        # before the actual weight-store owner is constructed.
        if hasattr(cpu_probe, 'close'):
            cpu_probe.close()
    module,cls = architecture(index)
    if eagle_draft:
        from mana_engine.backends.gpt_oss.gpt_eagle import GptEagleModel
        cls = GptEagleModel
    if index.architecture == 'glm5_next' and args.attention_backend != 'auto':
        raise ValueError('GLM uses its architecture-specific KDA/DSA attention')
    tokenizer,ids,rendered = render_prompt(args.model,args.prompt,args.raw)
    if args.pad_tokens:
        needle = tokenizer.encode('Remember this code from the beginning of the document: violet-7319.\n',add_special_tokens=False).ids
        seed = tokenizer.encode('This is a context retention test. The following paragraphs describe ordinary background information about storage and computation. ',add_special_tokens=False).ids
        padding = needle+(seed*((args.pad_tokens+len(seed)-1)//len(seed)))
        padding = padding[:args.pad_tokens]
        if args.raw:
            ids = padding+ids
        else:
            # Long chat input belongs inside the user turn, not before BOS or
            # outside the checkpoint's chat delimiters. Retokenization may
            # change the exact count at the concatenation boundary.
            padded = tokenizer.decode(padding,skip_special_tokens=False)+'\n'+args.prompt
            tokenizer,ids,rendered = render_prompt(args.model,padded,False)
    if len(ids)+args.tokens>args.context:
        raise ValueError('prompt plus requested output exceeds --context')
    if hasattr(module,'required_dense_names'):
        names = module.required_dense_names(index.config)
    elif hasattr(module,'dense_names'):
        names = module.dense_names(index.config)
    else:
        names = cls.dense_names(index.config)
    if hasattr(module,'kv_bytes'):
        kv = module.kv_bytes(index.config,args.context)
    else:
        kv = cls.kv_bytes(args.context,index.config)
    glm_latent_device='gpu'
    ram_kv_bytes=0
    if index.architecture=='glm5_next':
        placement=getattr(args,'glm_kv_placement','auto')
        glm_latent_device=('ram' if args.context>=262144 else 'gpu') if placement=='auto' else placement
        if glm_latent_device=='ram':
            if args.reference_kernels:raise ValueError('RAM latent KV requires native GLM kernels')
            from mana_engine.adapters.glm.glm_latent import ram_latent_bytes
            ram_kv_bytes=ram_latent_bytes(index.config,args.context)
            kv-=ram_kv_bytes
        if getattr(args,'glm_gpu_copy_mib',1024)<0:raise ValueError('GLM migration budget must be nonnegative')
        if getattr(args,'glm_gpu_placement','fixed')=='online' and execution!='native':
            raise ValueError('GLM online placement requires native decode')
    prefix_bytes = module.prefix_bytes(index.config,args.context) if args.prefix_reuse and hasattr(module,'prefix_bytes') else 0
    kv += prefix_bytes
    eagle_reserve = None
    if eagle_draft:
        from mana_engine.backends.gpt_oss.hf_gpt_eagle_budget import eagle_gpu_reserve
        eagle_reserve = eagle_gpu_reserve(
            eagle_draft, index.text_config, args.context, getattr(args,'eagle_depth',3))
        kv += eagle_reserve['total_bytes']
    from mana_engine.core.memory import inference_capacity
    capacity_plan={}
    ram,gpu = inference_capacity(torch,args.ram_gib,args.gpu_gib,receipt=capacity_plan)
    sources = [Path(__file__), Path(module.__file__)]
    sources.extend(project_path('mana_engine/backends/shared/' + name + '.py')
                   for name in ('hf_runtime', 'hf_quant', 'hf_session', 'hf_expert_descriptor'))
    sources.extend([project_path('native/hf/quant.cu'), project_path('mana_engine/core/execution_defaults.py'),
                    project_path('mana_engine/core/gpu_cache.py')])
    if index.architecture == 'minimax_m2':
        sources.append(project_path('mana_engine/adapters/mimo/mimo.py'))
    sources.extend(project_path('mana_engine/core/' + name + '.py') for name in
                   ('cuda_upload', 'expert_arena', 'weight_runtime', 'cache', 'virtual_arena',
                    'memory', 'windows_gpu', 'budget'))
    if not args.reference_kernels:
        sources.append(native_artifact_path('build/hf/quant_cuda.dll'))
    if args.expert_backend == 'hybrid':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/shared/hf_cpu.py','mana_engine/backends/shared/hf_hybrid.py',
                                              'native/hf/cpu.cpp', 'native/expert_simd.h'))
        if cpu_execution == 'team':
            sources.extend(native_artifact_path(name) for name in ('native/hf/cpu_team.cpp',
                'scripts/build_hf_cpu_team.py','build/hf/hf_cpu_team.dll'))
        else:
            sources.append(native_artifact_path('build/hf/hf_cpu.dll'))
    if execution in ('graph','graph-fused','graph-stateful','native'):
        sources.append(project_path('mana_engine/backends/shared/hf_decode_graph.py'))
        if index.architecture == 'glm5_next':
            sources.append(project_path('mana_engine/backends/shared/hf_glm_decode_graph.py'))
            sources.append(project_path('mana_engine/backends/shared/stateful_decode_graph.py'))
    if expert_execution == 'native':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/gpt_oss/hf_gpt_native.py','native/hf/gpt_native.cu',
            'native/hf/gpt_service.h','native/hf/gpt_service.cpp',
            'scripts/build_hf_native.py','build/hf/gpt_native.dll'))
    if execution == 'native' and index.architecture != 'gpt_oss':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/shared/compiled_decoder.py','mana_engine/backends/shared/compiled_decode_program.py',
            'mana_engine/backends/shared/online_placement.py','mana_engine/backends/gpt_oss/hf_gpt_online.py',
            'mana_engine/backends/gpt_oss/hf_gpt_placement.py',
            'native/hf/decode_runtime.cpp','scripts/build_decode_runtime.py',
            'build/hf/decode_runtime.dll','build/hf/decode_runtime_manifest.json'))
    if execution == 'native' and index.architecture == 'gpt_oss':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/gpt_oss/hf_gpt_decoder.py',
            'mana_engine/backends/gpt_oss/hf_gpt_token_graph.py',
            'native/hf/gpt_decoder.cpp', 'native/hf/gpt_decoder.h',
            'native/hf/gpt_graph_kernels.cu', 'native/hf/gpt_graph_kernels.h',
            'scripts/build_gpt_graph_kernels.py',
            'scripts/build_hf_decoder.py', 'build/hf/gpt_decoder.dll'))
        if native_token_graph:
            sources.append(native_artifact_path('build/hf/gpt_graph_kernels.dll'))
    if index.architecture == 'gpt_oss':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/gpt_oss/hf_gpt_prefill.py',
            'mana_engine/backends/gpt_oss/hf_gpt_placement.py','mana_engine/backends/gpt_oss/hf_gpt_online.py','mana_engine/backends/gpt_oss/hf_gpt_gpu_epoch.py'))
        if prefill_execution in ('native-gpu','native-gpu-eager'):
            sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/gpt_oss/hf_gpt_prefill_pipeline.py',
                'native/hf/gpt_prefill_pipeline.cu','native/hf/gpt_prefill_pipeline.h',
                'scripts/build_hf_prefill.py','build/hf/gpt_prefill.dll'))
    if index.architecture == 'glm5_next':
        sources.extend(native_artifact_path(name) for name in ('mana_engine/adapters/glm/glm_dsa.py','mana_engine/adapters/glm/glm_latent.py',
            'mana_engine/adapters/glm/glm_online.py','mana_engine/backends/gpt_oss/hf_gpt_online.py','mana_engine/backends/gpt_oss/hf_gpt_placement.py'))
        if glm_latent_device == 'ram':
            sources.extend(native_artifact_path(name) for name in ('native/hf/glm_latent.cu','scripts/build_glm.py',
                'build/hf/glm_latent.dll','build/hf/glm_latent_manifest.json'))
    if prefill_window:
        sources.append(project_path('mana_engine/core/prefill_reuse.py'))
        sources.append(project_path('mana_engine/core/prefill_budget.py'))
    placement_profile = getattr(args,'gpu_placement_profile',None)
    placement_options = {}
    if placement_profile:
        if gpu_placement != 'online':
            raise ValueError('--gpu-placement-profile requires --gpu-placement online')
        from mana_engine.backends.gpt_oss.hf_gpt_profile import load_placement_profile
        placement_options = load_placement_profile(placement_profile,index.summary())
        sources.extend((project_path('mana_engine/backends/gpt_oss/hf_gpt_profile.py'),Path(placement_profile)))
    if prefill_reuse:
        sources.extend(native_artifact_path(name) for name in ('mana_engine/backends/gpt_oss/hf_gpt_prefill_prior.py','mana_engine/backends/gpt_oss/hf_gpt_prefill_reuse.py'))
        sources.append(Path(prefill_prior) if prefill_prior else project_path('mana_engine/data/gpt_oss_120b_prior.json'))
    if eagle_draft:
        sources.extend(native_artifact_path(name) for name in (
            'mana_engine/backends/gpt_oss/gpt_eagle.py', 'mana_engine/backends/gpt_oss/gpt_eagle_draft.py',
            'mana_engine/backends/gpt_oss/hf_gpt_eagle.py', 'mana_engine/backends/gpt_oss/hf_gpt_eagle_graphs.py',
            'mana_engine/backends/gpt_oss/hf_gpt_eagle_budget.py',
            'native/hf/gpt_eagle.h', 'native/hf/gpt_eagle.cpp',
            'native/hf/gpt_eagle_window.inl', 'native/hf/gpt_eagle_cpu.cpp',
            'native/hf/gpt_eagle_kernels.cu', 'scripts/build_gpt_eagle.py',
            'build/hf/gpt_eagle.dll', 'build/hf/gpt_eagle_cpu.dll',
            'build/hf/gpt_eagle_kernels.dll'))
        sources.append(Path(eagle_draft)/'config.json')
    fingerprint = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    arguments_fingerprint = hashlib.sha256(json.dumps(vars(args),sort_keys=True,
        separators=(',',':'),ensure_ascii=True).encode('utf-8')).hexdigest()
    prompt_fingerprint = {name:hashlib.sha256((Path(args.model)/name).read_bytes()).hexdigest()
                          for name in ('tokenizer.json','tokenizer_config.json','chat_template.jinja','generation_config.json')
                          if (Path(args.model)/name).is_file()}
    print('Loading %s; managed RAM %.2f GiB, GPU %.2f GiB; context %d (actual prompt %d)'%
          (index.architecture,ram/2**30,gpu/2**30,args.context,len(ids)),flush=True)
    started = time.perf_counter()
    # GLM sparse prefill can use the full 1 GiB operator workspace. Its native
    # decoder retains a separate graph pool (bounded to 512 MiB), also while a
    # subsequent request prefills. Leave that space out of the expert arena.
    native_graph_reserve = 512*2**20 if index.architecture == 'glm5_next' and execution == 'native' else 0
    from mana_engine.core.prefill_budget import window_budget, PrefillWindowBudget
    prefill_reserve=(window_budget(index.config,2 if index.architecture=='glm5_next' else 1,
                                  min(prefill_window,args.context)) if prefill_window else PrefillWindowBudget())
    store = HFWeights(index,torch,names,ram,gpu,kv,workspace=1024*2**20+native_graph_reserve,
                      policy=args.policy,direct=not args.buffered,native=not args.reference_kernels,
                      expert_backend=args.expert_backend,host_register_bytes=ram if args.host_register_gib is None else int(args.host_register_gib*2**30),
                      compact_dense=args.compact_dense,cpu_threads=args.cpu_threads,
                      cpu_experts=args.cpu_experts,ram_kv_bytes=ram_kv_bytes,
                      prefill_host_bytes=prefill_reserve.host_bytes,prefill_gpu_bytes=prefill_reserve.gpu_bytes)
    model = None
    results=[]
    try:
        store.compact_dense_gemv = bool(getattr(args, 'compact_dense_gemv', False))
        if cpu_execution != 'openmp':
            store.configure_cpu_execution(cpu_execution)
        model_options = dict(context=args.context)
        if index.architecture in ('gpt_oss','mimo_v2','minimax_m2'):
            model_options['attention_backend'] = args.attention_backend
        if index.architecture=='glm5_next':model_options['latent_device']=glm_latent_device
        model = cls(index.config,store,**model_options)
        if index.architecture=='glm5_next':
            model.dsa_prefill_batch=getattr(args,'glm_dsa_prefill_batch',True)
            model.native_gpu_placement=args.gpu_placement=='online'
            model.native_gpu_interval=getattr(args,'glm_gpu_interval',16)
            model.native_gpu_copy_mib=getattr(args,'glm_gpu_copy_mib',1024)
        if index.architecture in ('mimo_v2','glm5_next','minimax_m2'):
            model.native_gpu_placement=args.gpu_placement=='online'
            model.native_gpu_interval=args.gpu_placement_interval
            model.native_gpu_copy_mib=args.gpu_placement_copy_mib
            model.native_handoff=native_cpu_handoff
            model.native_transfer_graph=expert_graph
            model.native_deferred_faults=deferred_faults
            model.native_copy_engine=copy_engine
            model.native_fault_group=fault_group
            model.native_wide_graphs=wide_graphs
            model.prefill_window,model.prefill_micro=prefill_window,args.chunk
        if index.architecture == 'gpt_oss':
            model.prefill_execution = prefill_execution
            model.prefill_reuse = prefill_reuse
            model.prefill_prior_path = prefill_prior
            model.gpu_placement_options = placement_options
            model.prefill_residency = prefill_residency
            model.prefill_tail_tokens = getattr(args,'prefill_tail_tokens',8)
            model.gpu_placement = gpu_placement
            model.gpu_placement_copy_mib = getattr(args,'gpu_placement_copy_mib',1024)
            model.gpu_placement_interval = placement_interval
            model.native_token_graph = native_token_graph
            model.native_cpu_handoff = native_cpu_handoff
            model.prefill_batch_experts = prefill_batch
        configure_decode_execution(store,model,execution)
        configure_expert_execution(store,expert_execution,model)
        if eagle_draft:
            with torch.inference_mode():
                model.enable_eagle(eagle_draft,getattr(args,'eagle_depth',3))
        from mana_engine.backends.shared.hf_session import HFSession
        session = HFSession(model,store,checkpoint_prefix=args.prefix_reuse)
        chunk = min(args.chunk,getattr(model,'max_chunk',args.chunk))
        chunk = prefill_window or chunk
        startup = time.perf_counter()-started
        generation_path = Path(args.model)/'generation_config.json'
        generation = json.loads(generation_path.read_text()) if generation_path.exists() else {}
        eos = generation.get('eos_token_id',index.text_config.get('eos_token_id',[]))
        eos = set(eos if isinstance(eos,list) else [eos])
        if session_handler is not None:
            return session_handler(dict(index=index, model=model, store=store, tokenizer=tokenizer, session=session, capacity_plan=capacity_plan,
                chunk=chunk, eos=eos, torch=torch, args=args))
        for repeat in range(args.repeat):
            if not args.prefix_reuse:
                session.reset()
            before = store.stats()
            graph_stats = getattr(model,'decode_graph_stats',None)
            graph_before = graph_stats() if callable(graph_stats) else {}
            native_stats = getattr(model, 'native_stats', lambda: {})
            native_before = native_stats()
            output=[];times=[];emitted='';start=time.perf_counter()
            with torch.inference_mode():
                if args.prefix_reuse:
                    def progress(done,total):
                        if total>1024 and ((done-1)//chunk%8==0 or done==total):
                            print('prefill %d/%d'%(done,total),flush=True)
                    logits,reused = session.prefill(ids,chunk,progress=progress)
                else:
                    reused=0
                    for offset in range(0,len(ids),chunk):
                        logits=session.forward(ids[offset:offset+chunk])
                        if len(ids)>1024 and offset//chunk%8==0:
                            print('prefill %d/%d'%(min(offset+chunk,len(ids)),len(ids)),flush=True)
                prefill_stats = store.stats()
                def deliver(token):
                    nonlocal emitted
                    output.append(token);times.append(time.perf_counter())
                    display = tokenizer.decode(output,skip_special_tokens=False)
                    # Byte-level BPE may split a Chinese character across tokens.
                    if display.startswith(emitted) and not display.endswith('\ufffd'):
                        print(display[len(emitted):],end='',flush=True)
                        emitted=display
                session.generate(logits, args.tokens, eos, deliver)
            torch.cuda.synchronize()
            # Account for the two most recent copies too; they need not have
            # been retired by a subsequent staging-slot reuse.
            store.uploader.flush()
            completed = time.perf_counter()
            display = tokenizer.decode(output,skip_special_tokens=False)
            if display.startswith(emitted):
                print(display[len(emitted):],end='',flush=True)
            after=store.stats()
            result=dict(repeat=repeat,input_tokens=len(ids),reused_prefix_tokens=reused,output_tokens=len(output),token_ids=output,
                text=tokenizer.decode(output,skip_special_tokens=False),ttft_seconds=times[0]-start,
                decode_tok_s=(len(output)-1)/(completed-times[0]) if len(output)>1 else None,
                decode_delivery_tok_s=(len(output)-1)/(times[-1]-times[0]) if len(output)>1 else None,
                decode_timing='completion including history/retention and final synchronization',
                total_seconds=completed-start,last_token_seconds=times[-1]-start,
                expert_read_bytes=after['expert_read_bytes']-before['expert_read_bytes'],
                decode_expert_read_bytes=after['expert_read_bytes']-prefill_stats['expert_read_bytes'],
                prefill_expert_read_bytes=prefill_stats['expert_read_bytes']-before['expert_read_bytes'],
                upload_bytes=after['upload_bytes']-before['upload_bytes'],stats=after)
            result['gpu_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
            result['gpu_peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
            result['gpu_peak_scope'] = 'process lifetime including startup and prior requests'
            native_after = native_stats()
            if native_after:
                result.update(native_stats=native_after, native_counter_delta={key: value-native_before.get(key,0)
                              for key,value in native_after.items() if type(value) in (int,float)})
            if callable(graph_stats):
                graph_after = graph_stats()
                result['decode_graph_stats'] = graph_after
                result['decode_graph_capture_count'] = graph_after['capture_count']-graph_before['capture_count']
                result['decode_graph_capture_seconds'] = graph_after['capture_seconds']-graph_before['capture_seconds']
            from mana_engine.core.memory import process_memory
            result.update(process_memory())
            results.append(result)
            result['tokens_match_first_request'] = output == results[0]['token_ids']
            print('\nTTFT %.3f s | decode %s tok/s | expert reads %.1f MiB'%
                (result['ttft_seconds'],('%.3f'%result['decode_tok_s']) if result['decode_tok_s'] else 'n/a',result['expert_read_bytes']/2**20),flush=True)
            report=dict(backend='mana_engine-native-hf',model=index.summary(),startup_seconds=startup,
                scope='text; original checkpoint weights; greedy target-only generation',
                environment=dict(torch=torch.__version__,cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(),os=platform.platform(),
                    omp_wait_policy=os.environ.get('OMP_WAIT_POLICY')),
                policies=['encoded SSD demand reads',args.policy+' retention','bounded RAM/GPU arenas',
                          args.expert_backend+' expert execution',
                          execution+' single-token execution',
                          'compact FP8 dense residency' if args.compact_dense else 'decoded dense residency',
                          'bounded registered H2D' if args.host_register_gib is None or args.host_register_gib else 'staged H2D'],
                context_capacity=args.context,prefix_checkpoint_capacity_bytes=prefix_bytes,effective_chunk=chunk,arguments=vars(args),results=results,
                native_graph_reserve_bytes=native_graph_reserve,
                source_sha256=fingerprint,prompt_files_sha256=prompt_fingerprint,
                arguments_sha256=arguments_fingerprint)
            if index.architecture == 'gpt_oss':
                report['native_cpu_handoff'] = native_cpu_handoff
            if index.architecture in ('mimo_v2','glm5_next','minimax_m2'):
                report['native_options']=dict(copy_engine=copy_engine,fault_group=fault_group,
                    handoff=native_cpu_handoff,expert_graph=expert_graph,deferred_faults=deferred_faults)
            report['cpu_execution'] = cpu_execution
            cpu_backend = getattr(store, '_cpu_executor', None)
            if cpu_backend is not None:
                report['cpu_library_path'] = cpu_backend.library_path
                if cpu_execution == 'team':
                    report['cpu_team_configuration'] = dict(threads=args.cpu_threads,
                        dynamic_rows=True, physical_pin=False, chunk_rows=64,
                        participants_include_master=True)
                    report['cpu_team_stats'] = cpu_backend.team_stats()
            if eagle_draft:
                report['eagle'] = dict(checkpoint=str(Path(eagle_draft).resolve()),depth=model.eagle.depth,
                    backend='native-cpp',report=dict(model.eagle.last_report),graphs=model.eagle.graphs.stats(),
                    gpu_placement='fixed-per-request',gpu_reservation=eagle_reserve)
            report['attention_backend'] = getattr(model,'attention_backend','architecture-specific')
            report['attention_fallback_reason'] = getattr(model,'attention_fallback_reason',None)
            if index.architecture == 'glm5_next':
                report.update(glm_latent_device=glm_latent_device,ram_latent_bytes=ram_kv_bytes,
                              glm_dsa_prefill_batch=model.dsa_prefill_batch)
                report['kda_backend'] = ('native' if getattr(model,'native_kda',False)
                    and getattr(store.kernels,'has_kda',False) else 'torch')
            path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('result: '+str(Path(args.output).resolve()))
        return 0
    finally:
        if model is not None and hasattr(model,'close'):
            model.close()
        store.close()
