from mana_engine.layout import project_path
import argparse
import json
import sys
import time
from pathlib import Path
from mana_engine.core.memory import parse_gib

from mana_engine.layout import model_path
DEFAULT_MODEL=model_path('MiniMax-M2.7-GGUF-UD-Q4_K_M')


def add_commands(commands):
    for name in ('minimax-inspect','minimax-run','minimax-chat'):
        p=commands.add_parser(name,help='MiniMax M2 GGUF text adapter')
        p.add_argument('--model',default=str(DEFAULT_MODEL) if DEFAULT_MODEL else None,required=DEFAULT_MODEL is None)
        p.add_argument('--output',default=str(project_path('runs/minimax-single.json')) if name=='minimax-run' else None)
        if name=='minimax-inspect':continue
        p.add_argument('--ram-gib',type=parse_gib,default=None,help='managed capacity in GiB, or auto for currently available RAM')
        p.add_argument('--vram-gib',type=parse_gib,default=None,help='managed capacity in GiB, or auto without an allocator hard cap')
        p.add_argument('--context',type=int,default=1024)
        p.add_argument('--chunk',type=int,default=None,help='native default follows the architecture prefill profile')
        p.add_argument('--tokens',type=int,default=256)
        p.add_argument('--policy',choices=('frequency','retained'),default='retained')
        p.add_argument('--gpu-policy',choices=('frequency','retained','reuse'),help='GPU-only retention; reuse counts all prefill route positions and gradually ages history')
        p.add_argument('--execution',choices=('optimized','serial'),default='optimized')
        p.add_argument('--cpu-experts',type=int,default=None,
                       help='maximum GPU-missing experts on CPU (native default 6); 0 keeps GPU-only decode')
        p.add_argument('--cpu-threads',type=int,default=16,
                       help='AVX2 or AVX-512 CPU expert threads; build_minimax_cpu.py is required')
        p.add_argument('--pinned-ram-gib',type=parse_gib,default=None,help='pin existing RAM arena pages for direct uploads, 0 uses staging only. Auto uses staging on Windows with DFlash and covers the arena otherwise')
        p.add_argument('--prompt',default='用中文简短回答：法国的首都是哪里？' if name=='minimax-run' else None)
        p.add_argument('--raw',action='store_true')
        p.add_argument('--reference',action='store_true',help='dequantize and use F32 GEMM for numerical comparison')
        p.add_argument('--decode-execution',choices=('python','native'),default=None,
                       help='default native; reference/serial/DFlash keep Python control')
        p.add_argument('--native-cpu-handoff',choices=('worker','persistent'),default=None,
                       help='default persistent with native decoding')
        p.add_argument('--native-expert-graph',action=argparse.BooleanOptionalAction,default=None,
                       help='default on with persistent handoff; --no-native-expert-graph disables')
        p.add_argument('--native-deferred-faults',action=argparse.BooleanOptionalAction,default=None,
                       help='default on with persistent handoff; --no-native-deferred-faults disables')
        p.add_argument('--native-fault-group',type=int,default=None,help='native rollback scope in layers; default 8, 0 uses whole-token rollback')
        p.add_argument('--native-copy-engine',action=argparse.BooleanOptionalAction,default=None,
                       help='default DMA uploads with persistent native decoding')
        p.add_argument('--native-attention',action=argparse.BooleanOptionalAction,default=None,
                       help='default fused single-query F32 attention with native decode')
        p.add_argument('--native-gqa-broadcast',action=argparse.BooleanOptionalAction,default=None,
                       help='grouped KV views for the SDPA fallback; --no-native-attention selects it')
        p.add_argument('--prefill-window',type=int,default=None,
                       help='default up to 512 aligned to chunk/context; 0 disables expert reuse')
        p.add_argument('--gpu-placement',choices=('fixed','online'),default=None,help='native window replacement of ready RAM experts; explicit online mode; short-request default remains fixed')
        p.add_argument('--gpu-placement-interval',type=int,choices=(8,16,32),default=16)
        p.add_argument('--gpu-placement-copy-mib',type=int,default=1024)
        p.add_argument('--buffered',action='store_true',help='explicitly allow OS file caching')
        p.add_argument('--trace',action='store_true')
        p.add_argument('--prefix-cache',choices=('on','off'),default='off',
                       help='reuse exact-token complete prefill chunks between requests')
        p.add_argument('--draft-model',help='local NVIDIA MiniMax-M2.7-DFlash directory; external draft, not native MTP')
        p.add_argument('--speculative-tokens',type=int,choices=(0,1,3,7),default=0,
                       help='external DFlash candidate tokens per target verification; requires --draft-model')


def run_command(args):
    if args.command=='minimax-inspect':
        from mana_engine.adapters.minimax.gguf_weights import MiniMaxIndex
        result=MiniMaxIndex(args.model).summary()
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if args.output:
            p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return
    # Default CLI and Studio use the same product GGUF worker. Explicit
    # reference, DFlash and older diagnostic controls retain their own adapter.
    diagnostic=('native_cpu_handoff','native_expert_graph','native_deferred_faults',
        'native_fault_group','native_copy_engine','native_attention','native_gqa_broadcast',
        'prefill_window','gpu_placement')
    project_native=(not args.reference and args.execution=='optimized' and not args.draft_model
        and not args.speculative_tokens and not args.buffered and not args.trace
        and args.decode_execution in (None,'native') and args.policy=='retained'
        and args.gpu_policy in (None,'retained','reuse')
        and all(getattr(args,k,None) is None for k in diagnostic))
    if project_native:
        from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel
        model=NativeGGUFModel(args.model,context=args.context,chunk=args.chunk,
            ram_gib=args.ram_gib,gpu_gib=args.vram_gib,cpu_experts=args.cpu_experts,
            cpu_threads=args.cpu_threads,pinned_ram_gib=args.pinned_ram_gib,timeout=7200)
    else:
        if args.chunk is None:args.chunk=64
        from mana_engine.core.execution_defaults import resolve_minimax
        resolve_minimax(args)
        from mana_engine.adapters.minimax.minimax import MiniMaxModel
        if args.speculative_tokens and not args.draft_model:
            raise ValueError('--speculative-tokens requires --draft-model')
        if args.speculative_tokens and args.prefix_cache=='on':
            raise ValueError('DFlash currently requires --prefix-cache off')
        if type(args.native_fault_group) is not int or not 0<=args.native_fault_group<=128 or (args.native_fault_group and not args.native_deferred_faults):
            raise ValueError('native fault group requires deferred faults and a layer count in 0..128')
        if args.gpu_placement=='online' and args.decode_execution!='native':
            raise ValueError('online placement requires native decode')
        if args.gpu_placement_copy_mib<0: raise ValueError('GPU copy budget must be nonnegative')
        last=[0.]
        def progress(info):
            now=time.monotonic()
            if now-last[0]>=10:
                print('MiniMax positions %d..%d, layer %d/%d' % (info['position'],info['position']+info['tokens']-1,
                      info['layer'],info['layers']),file=sys.stderr,flush=True)
                last[0]=now
        print('Loading Mana Engine MiniMax; RAM %s / GPU %s GiB' %
              ('auto' if args.ram_gib is None else args.ram_gib,'auto' if args.vram_gib is None else args.vram_gib),file=sys.stderr,flush=True)
        model=MiniMaxModel(args.model,args.ram_gib,args.vram_gib,args.context,args.chunk,args.policy,
                           not args.buffered,args.reference,progress,args.trace,args.execution,args.pinned_ram_gib,gpu_policy=args.gpu_policy,
                           draft_model=args.draft_model,cpu_experts=args.cpu_experts,cpu_threads=args.cpu_threads,
                           decode_execution=getattr(args,'decode_execution','python'),
                           native_handoff=getattr(args,'native_cpu_handoff','worker'),
                           native_expert_graph=getattr(args,'native_expert_graph',False),
                           native_deferred_faults=getattr(args,'native_deferred_faults',False),
                           native_copy_engine=args.native_copy_engine,native_gqa_broadcast=args.native_gqa_broadcast,
                           native_attention=args.native_attention,
                           prefill_window=getattr(args,'prefill_window',0))
        model.native_fault_group=args.native_fault_group
        model.native_gpu_placement=args.gpu_placement=='online'
        model.native_gpu_interval=args.gpu_placement_interval
        model.native_gpu_copy_mib=args.gpu_placement_copy_mib
    history=[]
    try:
        while True:
            prompt=args.prompt if args.prompt is not None else input('you> ').strip()
            if prompt in ('/quit','/exit'):break
            if prompt=='/clear':
                history.clear();model.clear() if project_native else model.reset();continue
            if not prompt:continue
            pending=history+[dict(role='user',content=prompt)]
            if project_native:
                count=model.inspect_prompt(prompt,raw=args.raw,messages=pending)['input_tokens']
            else:
                count=len(model.tokenizer.encode(prompt,args.raw,messages=pending)[0])
            if count+args.tokens>args.context and args.command=='minimax-chat' and args.prompt is None:
                print('Context capacity exceeded; use /clear or shorten the input.',file=sys.stderr)
                continue
            printed=['']
            def output(ids,text):
                stable=text.removesuffix('[e~[').rstrip('\ufffd')
                if stable.startswith(printed[0]):
                    print(stable[len(printed[0]):],end='',flush=True);printed[0]=stable
            messages=history+[dict(role='user',content=prompt)]
            if project_native:
                result=model.generate(prompt,args.tokens,raw=args.raw,messages=messages,
                    on_token_ids=output,prefix_cache=args.prefix_cache=='on')
                result.update(finish_reason=result.get('finish_reason','stop' if result['generated_tokens']<args.tokens else 'length'),
                    decode_tokens_per_second=result['decode_toks_per_s'],
                    decode_stats={'expert_read_bytes':result['decode_expert_read_bytes']},
                    prefix_cache={'reused_tokens':result['reused_prefix_tokens'],
                                  'prefilled_tokens':result['input_tokens']-result['reused_prefix_tokens']})
            else:
                result=model.generate(prompt,args.tokens,args.raw,output,messages,
                                      reuse_prefix=args.prefix_cache=='on',speculative_tokens=args.speculative_tokens)
            print()
            print('TTFT %.2f s | decode %s tok/s | decode expert reads %.2f GiB' %
                (result['ttft_ms']/1000,'n/a' if result['decode_tokens_per_second'] is None else '%.2f'%result['decode_tokens_per_second'],
                 result['decode_stats']['expert_read_bytes']/2**30),file=sys.stderr,flush=True)
            if args.prefix_cache=='on':
                print('KV prefix: reused %d / prefilled %d prompt tokens' %
                      (result['prefix_cache']['reused_tokens'],result['prefix_cache']['prefilled_tokens']),
                      file=sys.stderr,flush=True)
            if result['finish_reason']=='length':
                print('Output token limit reached; the answer may be incomplete. Increase --tokens to allow more thinking/output.',file=sys.stderr)
            if args.output:
                p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            if args.command=='minimax-run' or args.prompt is not None:break
            reply=result['text'].removesuffix('[e~[')
            assistant=dict(role='assistant',content=reply)
            if not args.raw:
                # Keep a truncated thought out of the visible answer/history.
                thought,separator,answer=reply.partition('</think>')
                assistant.update(content=answer.lstrip('\n') if separator else '',reasoning_content=thought)
            history=messages+[assistant]
    except (EOFError,KeyboardInterrupt):
        pass
    finally:
        model.close()
