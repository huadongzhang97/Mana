from mana_engine.layout import project_path
import json
import sys
import time
from pathlib import Path
from mana_engine.core.memory import parse_gib

from mana_engine.layout import model_path
DEFAULT_MODEL=model_path('DeepSeek-V4-Flash-Safetensors-MXFP4-FP8')


def add_commands(commands):
    p=commands.add_parser('deepseek-prepare-native',help='import official MXFP4 weights for the independent native graph; no expert requantization')
    p.add_argument('--model',default=str(DEFAULT_MODEL) if DEFAULT_MODEL else None,required=DEFAULT_MODEL is None)
    p.add_argument('--output',required=True)
    p.add_argument('--python',default=None)
    p=commands.add_parser('deepseek-prepare-mtp-native',help='prepare a local trained draft for the independent native target')
    p.add_argument('--model',default=str(DEFAULT_MODEL) if DEFAULT_MODEL else None,required=DEFAULT_MODEL is None)
    p.add_argument('--target',default=None)
    p.add_argument('--output',required=True)
    p.add_argument('--python',default=None)
    for name in ('deepseek-inspect','deepseek-run','deepseek-chat'):
        p=commands.add_parser(name,help='DeepSeek V4 FP4/FP8 text adapter')
        p.add_argument('--model',default=str(DEFAULT_MODEL) if DEFAULT_MODEL else None,required=DEFAULT_MODEL is None)
        p.add_argument('--output',default=str(project_path('runs/deepseek-single.json')) if name=='deepseek-run' else None)
        if name=='deepseek-inspect':continue
        p.add_argument('--cpu-threads',type=int,default=16)
        p.add_argument('--ram-gib',type=parse_gib,default=None,help='expert RAM capacity including staging in GiB, or auto for available RAM minus runtime headroom')
        p.add_argument('--vram-gib',type=parse_gib,default=None,help='GPU allocation budget in GiB, or auto for currently free VRAM')
        p.add_argument('--context',type=int,default=1024)
        p.add_argument('--chunk',type=int,default=None,help='auto native prefill batch; reference adapter defaults to 64')
        p.add_argument('--tokens',type=int,default=256)
        p.add_argument('--policy',choices=('frequency','retained'),default='retained')
        p.add_argument('--gpu-policy',choices=('frequency','retained','reuse'),help='GPU-only retention; reuse counts all prefill route positions and gradually ages history')
        p.add_argument('--execution',choices=('optimized','serial'),default='optimized')
        p.add_argument('--decode-schedule',choices=('compact','async','device'),default='compact',help='compact (default), async, or experimental GPU cache requiring the full expert pool in registered RAM')
        p.add_argument('--no-decode-graphs',action='store_true',help='disable fixed-shape FFN graph replay for comparison')
        p.add_argument('--pinned-ram-gib',type=parse_gib,default=64,help='pin existing RAM arena pages for direct uploads; auto covers the arena, 0 disables')
        p.add_argument('--prompt',default='用中文简短回答：法国的首都是哪里？' if name=='deepseek-run' else None)
        p.add_argument('--raw',action='store_true')
        p.add_argument('--reference',action='store_true',help='dequantize and use BF16 GEMM for numerical comparison')
        p.add_argument('--buffered',action='store_true',help='explicitly allow OS file caching')
        p.add_argument('--trace',action='store_true')
        p.add_argument('--thinking',action='store_true')
        p.add_argument('--mtp-model',help='independent local GGUF trained draft')
        p.add_argument('--draft-tokens',type=int,default=1,choices=range(1,6))
        p.add_argument('--draft-gpu-gib',type=parse_gib,default=1,help='MTP expert GPU cache; 0 loads the entire draft on GPU')


def run_command(args):
    if args.command=='deepseek-prepare-native':
        from mana_engine.backends.shared.native_import import prepare_deepseek
        print(json.dumps(prepare_deepseek(args.model,args.output,args.python),indent=2));return
    if args.command=='deepseek-prepare-mtp-native':
        from mana_engine.backends.shared.native_mtp import prepare
        print(json.dumps(prepare(args.model,args.target or args.model,args.output,args.python),indent=2));return
    if args.command=='deepseek-inspect':
        from mana_engine.adapters.deepseek.deepseek_weights import DeepSeekIndex
        result=DeepSeekIndex(args.model).summary()
        print(json.dumps(result,ensure_ascii=False,indent=2))
        if args.output:
            p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return
    from mana_engine.adapters.deepseek.native import load_deepseek as DeepSeekModel
    last=[0.]
    def progress(info):
        now=time.monotonic()
        if now-last[0]>=10:
            print('DeepSeek positions %d..%d, layer %d/%d' % (info['position'],info['position']+info['tokens']-1,
                  info['layer'],info['layers']),file=sys.stderr,flush=True)
            last[0]=now
    print('Loading Mana Engine DeepSeek; RAM %s / GPU %s GiB' %
          ('auto' if args.ram_gib is None else args.ram_gib,'auto' if args.vram_gib is None else args.vram_gib),file=sys.stderr,flush=True)
    model=DeepSeekModel(args.model,args.ram_gib,args.vram_gib,args.context,args.chunk,args.policy,
        not args.buffered,args.reference,progress,args.trace,args.thinking,args.execution,args.pinned_ram_gib,
        gpu_policy=args.gpu_policy,decode_schedule=args.decode_schedule,decode_graphs=not args.no_decode_graphs,
        cpu_threads=args.cpu_threads,mtp_model=args.mtp_model,draft_tokens=args.draft_tokens,draft_gpu_gib=args.draft_gpu_gib)
    history=[]
    try:
        while True:
            prompt=args.prompt if args.prompt is not None else input('you> ').strip()
            if prompt in ('/quit','/exit'):break
            if prompt=='/clear':
                history.clear()
                if hasattr(model,'clear_prefix_cache'):model.clear_prefix_cache()
                continue
            if not prompt:continue
            if not args.raw:
                pending=history+[dict(role='user',content=prompt)]
                count=len(model.tokenizer.encode(prompt,messages=pending)[0])
            else:
                count=len(model.tokenizer.encode(prompt,True)[0])
            if count+args.tokens>args.context and args.command=='deepseek-chat' and args.prompt is None:
                print('Context capacity exceeded; use /clear or shorten the input.',file=sys.stderr)
                continue
            printed=['']
            def output(ids,text):
                stable=text.removesuffix('<｜end▁of▁sentence｜>').rstrip('\ufffd')
                if stable.startswith(printed[0]):
                    print(stable[len(printed[0]):],end='',flush=True);printed[0]=stable
            messages=history+[dict(role='user',content=prompt)]
            result=model.generate(prompt,args.tokens,args.raw,output,messages)
            print()
            print('TTFT %.2f s | decode %s tok/s | decode expert reads %.2f GiB' %
                (result['ttft_ms']/1000,'n/a' if result['decode_tokens_per_second'] is None else '%.2f'%result['decode_tokens_per_second'],
                 result['decode_stats']['expert_read_bytes']/2**30),file=sys.stderr,flush=True)
            if result['finish_reason']=='length':
                print('Output token limit reached; the answer may be incomplete. Increase --tokens to allow more thinking/output.',file=sys.stderr)
            if args.output:
                p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
                p.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
            if args.command=='deepseek-run' or args.prompt is not None:break
            reply=result['text'].removesuffix('<｜end▁of▁sentence｜>')
            assistant=dict(role='assistant',content=reply)
            if not args.raw and args.thinking:
                # Keep a truncated thought out of the visible answer/history.
                thought,separator,answer=reply.partition('</think>')
                assistant.update(content=answer.lstrip('\n') if separator else '',reasoning_content=thought)
            history=messages+[assistant]
    except (EOFError,KeyboardInterrupt):
        pass
    finally:
        model.close()
