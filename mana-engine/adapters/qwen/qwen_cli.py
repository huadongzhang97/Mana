"""CLI entry points for the large-model native execution track."""
from mana_engine.layout import project_path, runtime_path, RUNTIME_ROOT, PROJECT_ROOT, location_key
import json
import importlib.util
import random
import statistics
from pathlib import Path

from mana_engine.core.model_paths import default_qwen_model
from mana_engine.core.memory import parse_gib


def live_arguments(p):
    p.add_argument('--model',default=None)
    p.add_argument('--ram-cache-gib',type=parse_gib,default=None)
    p.add_argument('--gpu-cache-gib',type=parse_gib,default=None)
    p.add_argument('--ram-headroom-gib',type=float,default=12)
    p.add_argument('--optimization',choices=('auto','manual'),default='auto')
    p.add_argument('--context',type=int,default=4096)
    p.add_argument('--prompt-cache',type=int,choices=(0,1),default=0,help='retain the active conversation prefix')
    p.add_argument('--prefill',type=lambda v:v if v=='auto' else int(v),default=None,help='allocated prefill chunk; automatic managed GPU target up to 8192')
    p.add_argument('--activation-gib',type=float,default=None,help='total live prefill checkpoint limit in GiB')
    p.add_argument('--prefill-schedule',choices=('auto','none','layer','capacity','fixed-none','fixed-safe','fixed-joint','joint','warm','reuse'),default=None)
    p.add_argument('--cpu-workers',type=int,default=16)
    p.add_argument('--cpu-experts',type=lambda v:None if v=='auto' else int(v),default=None,help='CPU quota up to the checkpoint routing width (8 or 10), or auto')
    p.add_argument('--io-workers',type=int,default=8)
    p.add_argument('--storage-adaptation',choices=('off','auto'),default=None,help='opt-in measured SSD concurrency, prefetch and placement feedback')
    p.add_argument('--adaptive-ram',action='store_true',help='opt in to live RAM resizing; disables the faster fixed pinned arena')
    p.add_argument('--fixed-ram',dest='adaptive_ram',action='store_false',help='keep the startup RAM capacity (default)')
    p.add_argument('--tokens',type=int,default=64)
    p.add_argument('--timeout',type=float,default=900)
    p.add_argument('--mtp',action='store_true',help='use a separately prepared native MTP draft; target verifies every proposal')
    p.add_argument('--mtp-model',help='independently prepared MTP GGUF')
    p.add_argument('--draft-tokens',type=int,default=1,choices=range(1,6))


def add_commands(commands):
    p = commands.add_parser("qwen-prepare", help="download verified Qwen Q2_0 GGUF for the product executor")
    p.add_argument("--output", default=None,
                   help="model directory; defaults to the configured local Qwen model path")
    p.add_argument("--download-only", action="store_true")
    p = commands.add_parser("qwen-mtp-prepare", help="prepare a local trained MTP head with the pinned GGML converter")
    p.add_argument("--model", required=True, help="local official safetensors directory")
    p.add_argument("--target", required=True, help="target GGUF model directory")
    p.add_argument("--output", required=True, help="new draft GGUF file")
    p.add_argument("--python", default=None, help="Python environment with converter dependencies")
    p = commands.add_parser("qwen-fp8-prepare", help="import local official FP8 weights without requantizing experts")
    p.add_argument("--model", required=True, help="official FP8 safetensors directory")
    p.add_argument("--output", required=True, help="independent prepared runtime directory")
    p.add_argument("--reference", required=True, help="prepared Qwen Q4_K_XL metadata/tokenizer reference")
    p = commands.add_parser("qwen-bf16-prepare", help="import official BF16 weights for native Qwen inference")
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--reference", required=True, help="GGUF for the same checkpoint and tokenizer")
    p = commands.add_parser("qwen-mtp-bind", help="verify and record an independent GGUF draft against a target precision")
    p.add_argument("--model", required=True)
    p.add_argument("--draft-model", required=True)
    p.add_argument("--runtime", default=None)
    p = commands.add_parser("qwen-build", help="compile Mana Engine native Qwen pipeline and run native checks")
    p.add_argument("--arch", default="86")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--routed-experts",type=int,choices=(8,10),default=10)
    p = commands.add_parser("qwen-run", help="live Qwen generation through the independent project executor")
    live_arguments(p)
    p.add_argument("--prompt", default="用中文回答：法国的首都是哪里？")
    p.add_argument("--output", default=str(project_path('runs/qwen-single.json')))
    p = commands.add_parser("qwen-chat", help="chat in this terminal; optionally share the same model over HTTP")
    live_arguments(p)
    p.set_defaults(ram_cache_gib=8, tokens=128)
    p.add_argument("--system", default=None)
    p.add_argument("--prompt", default=None, help="send one message and exit; otherwise chat interactively")
    p.add_argument("--engine-log", default=str(project_path('runs/chat/native.engine.log')))
    p.add_argument("--ledger", default=str(project_path('runs/chat/requests.jsonl')))
    p.add_argument("--serve", action="store_true", help="also start the HTTP API in this process")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18080)
    p.add_argument("--max-queued", type=int, default=2, help="shared terminal/API queue capacity beyond the running request")
    p.add_argument("--api-key", default=None)
    p = commands.add_parser("qwen-benchmark", help="live native ablation; fail if output token ids differ")
    live_arguments(p)
    p.add_argument("--schedules", default="none,auto")
    p.add_argument("--prompts", default=str(project_path('configs/qwen-prompts.json')))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warmup", type=int, default=1, help="unmeasured full requests per prompt and executor")
    p.add_argument("--output", default=str(project_path('runs/qwen-benchmark')))
    p = commands.add_parser("qwen-serve", help="persistent local chat API with a bounded serial request queue")
    live_arguments(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-queued", type=int, default=2)
    p.add_argument("--api-key", default=None)
    p.add_argument("--engine-log", default=str(project_path('runs/service/native.engine.log')))
    p.add_argument("--ledger", default=str(project_path('runs/service/requests.jsonl')))


def executor(args, target):
    from mana_engine.adapters.qwen.qwen import QwenExecutor
    return QwenExecutor(args.model if args.model is not None else default_qwen_model(),
        ram_cache_gib=args.ram_cache_gib,gpu_cache_gib=args.gpu_cache_gib,
        context=args.context,cpu_workers=args.cpu_workers,prefill=args.prefill,
        log=getattr(args,'engine_log',None) or target.with_suffix('.engine.log'),timeout=args.timeout,
        io_workers=args.io_workers,mtp=getattr(args,'mtp',False),mtp_model=getattr(args,'mtp_model',None),draft_tokens=getattr(args,'draft_tokens',1),
        prompt_cache=getattr(args,'prompt_cache',0),ram_headroom_gib=args.ram_headroom_gib,
        optimization=args.optimization,
        prefill_schedule=args.prefill_schedule or 'auto',activation_gib=getattr(args,'activation_gib',None),
        cpu_experts=args.cpu_experts,adaptive_ram=args.adaptive_ram,storage_adaptation=getattr(args,'storage_adaptation',None))



def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def benchmark(args):
    schedules=args.schedules.split(',')
    if not schedules or args.repeats<1 or args.warmup<0:raise ValueError('invalid benchmark settings')
    prompts=json.loads(Path(args.prompts).read_text(encoding='utf8'))
    if not prompts or not all(isinstance(p,str) and p.strip() for p in prompts):raise ValueError('prompts must be a nonempty string list')
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True);runs=[]
    for schedule in schedules:
        args.prefill_schedule=schedule
        with executor(args,root/schedule) as model:
            for i,prompt in enumerate(prompts):
                for _ in range(args.warmup):model.generate(prompt,args.tokens)
                for trial in range(args.repeats):
                    row=model.generate(prompt,args.tokens)
                    row.update(schedule=schedule,prompt_index=i,trial=trial,warmup_requests=args.warmup)
                    runs.append(row);write_json(root/'progress.json',runs)
    summaries=[]
    for schedule in schedules:
        rows=[r for r in runs if r['schedule']==schedule]
        summaries.append(dict(schedule=schedule,median_ttft_ms=statistics.median(r['ttft_ms'] for r in rows),
            median_decode_tps=statistics.median(r['decode_tokens_per_second'] or 0 for r in rows)))
    reference={r['prompt_index']:r['generated_token_ids'] for r in runs if r['schedule']==schedules[0]}
    matched=all(r['generated_token_ids']==reference[r['prompt_index']] for r in runs)
    write_json(root/'results.json',dict(runs=runs,summaries=summaries,matched_output_ids=matched,
        scope='same product API; expert cache budgets, not whole-process RAM limits'))
    print(json.dumps(summaries,indent=2))


def run_command(args):
    if args.command == 'qwen-mtp-prepare':
        from mana_engine.adapters.qwen.native_mtp import prepare
        print(prepare(args.model,args.target,args.output,args.python));return
    if args.command in ('qwen-fp8-prepare','qwen-bf16-prepare'):
        from mana_engine.adapters.qwen.native_fp8_import import prepare
        precision='bf16' if args.command=='qwen-bf16-prepare' else 'fp8'
        print(json.dumps(prepare(args.model,args.output,args.reference,precision=precision),indent=2));return
    if args.command == 'qwen-mtp-bind':
        from mana_engine.backends.shared.native_mtp import bind
        print(json.dumps(bind(args.model,args.draft_model,args.runtime),indent=2));return
    if args.command == "qwen-prepare":
        from mana_engine.adapters.qwen.qwen_prepare import prepare_qwen
        prepare_qwen(args.output if args.output is not None else default_qwen_model(), args.download_only)
        return
    if args.command == "qwen-build":
        path = project_path("scripts/build_qwen.py")
        spec = importlib.util.spec_from_file_location("mana_engine_qwen_builder", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.build(args.arch, args.jobs, args.routed_experts)
        return
    if args.command == "qwen-benchmark":
        benchmark(args)
        return
    if args.command == "qwen-serve":
        from mana_engine.serving.server import serve
        serve(args)
        return
    if args.command == "qwen-chat":
        from mana_engine.serving.chat import native_chat
        native_chat(args)
        return
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    print("Loading Qwen; expert cache RAM %s GiB, GPU %s GiB" %
          ("auto" if args.ram_cache_gib is None else args.ram_cache_gib, "auto" if args.gpu_cache_gib is None else args.gpu_cache_gib), flush=True)
    engine = executor(args, target)
    try:
        result = engine.generate(args.prompt, args.tokens)
    finally:
        engine.close()
    write_json(target, result)
    print(result["text"])
    rate = result["decode_tokens_per_second"]
    print("TTFT %.1f ms | decode %s tok/s | decode expert reads %.1f MiB" %
          (result["ttft_ms"], "%.2f" % rate if rate is not None else "n/a", result["expert_read_bytes"] / 2**20))
    print("backend: %s | policies: %s" % (result["backend"], ",".join(result["enabled_policies"]) or "baseline"))
    source = result.get("mana_engine_stats", {}).get("source", {})
    if source.get("prefill_schedule") == 6:
        print("prefill cache: %s | %s" % (source["prefill_auto_choice"], source["prefill_auto_reason"]))
    if result["mtp"]:
        stats = result.get("mtp_stats")
        if stats:
            print("MTP: accepted %d/%d drafts | mean verify width %.2f | buffers %.1f MiB" %
                  (stats["drafts_accepted"], stats["drafts_offered"], result.get("effective_spec_window_mean", 0),
                   stats["vram_bytes"] / 2**20))
        else:
            print("MTP: enabled; native per-request buffer metrics unavailable for this backend")
    print("result: " + str(target.resolve()))
