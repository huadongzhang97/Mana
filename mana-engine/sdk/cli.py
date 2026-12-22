import os

# Apply these defaults for both the console script and python -m entry points.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
from mana_engine.layout import project_path, python_roots
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

from threadpoolctl import threadpool_limits
import numpy as np

from mana_engine.reference.model import MixtralModel
from mana_engine.core.planner import Strategies
from mana_engine.reference.prepare import DEFAULT_MODEL, DEFAULT_REVISION, prepare
from mana_engine.core.report import write_report
from mana_engine.core.trace import replay
from mana_engine.adapters.qwen.qwen_cli import add_commands as add_qwen_commands, run_command as run_qwen_command
from mana_engine.adapters.minimax.minimax_cli import add_commands as add_minimax_commands, run_command as run_minimax_command
from mana_engine.adapters.deepseek.deepseek_cli import add_commands as add_deepseek_commands, run_command as run_deepseek_command
from mana_engine.adapters.hf.hf_cli import add_commands as add_hf_commands, run_command as run_hf_command

from mana_engine.adapters.deepseek41.cli import add_commands as add_deepseek41_commands, run_command as run_deepseek41_command

NAMES = ("baseline", "cache", "prefetch", "dispatch", "batching", "all")
def source_fingerprint():
    sources = [(prefix + "/" + p.relative_to(root).as_posix(), p)
               for prefix, root in python_roots() for p in root.rglob("*.py")
               if "_assets" not in p.relative_to(root).parts]
    digest = hashlib.sha256()
    for name, path in sorted(sources):
        digest.update(name.encode())
        digest.update(path.read_bytes())
    digest.update(project_path("native/expert.cu").read_bytes())
    return digest.hexdigest()


def live_arguments(parser):
    parser.add_argument("--model", required=True)
    parser.add_argument("--ram-mib", type=float, default=160, help="managed host allocations, including dense/KV/workspace/staging")
    parser.add_argument("--vram-mib", type=float, default=16, help="managed CUDA expert allocations plus scratch")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--tokens", type=int, default=24)
    parser.add_argument("--spec", type=int, default=4)
    parser.add_argument("--cpu-workers", type=int, default=2)
    parser.add_argument("--io-workers", type=int, default=2)
    parser.add_argument("--buffered", action="store_true", help="explicitly allow OS file caching")


def run_live(args, strategy, prompt, trace=None):
    if args.ram_mib <= 0 or args.vram_mib < 0 or args.cpu_workers <= 0 or args.io_workers <= 0:
        raise ValueError("budgets and worker counts must be positive (VRAM may be zero)")
    before = time.perf_counter()
    model = MixtralModel(args.model, Strategies.named(strategy), int(args.ram_mib*2**20),
                        int(args.vram_mib*2**20) if args.device == "cuda" else 0,
                        args.chunk, args.context, not args.buffered, trace,
                        args.cpu_workers, args.io_workers)
    try:
        model.runtime.calibrate()
        startup = (time.perf_counter()-before)*1000
        report = model.generate(prompt, args.tokens, args.spec, stop_eos=False)
        report["startup_and_calibration_ms"] = startup
        report["strategy"] = strategy
        report["source_fingerprint"] = source_fingerprint()
        report["python_version"] = sys.version
        report["numpy_version"] = np.__version__
        report["source_repo"] = model.runtime.store.manifest["source_repo"]
        report["source_revision"] = model.runtime.store.manifest["source_revision"]
        return report
    finally:
        model.close()


class EngineCommands:
    """Collect adapter parsers by operation. Adapter IDs stay private."""

    ACTIONS = {
        "run": "generate from a prompt",
        "chat": "start an interactive session",
        "serve": "start a local chat API",
        "inspect": "inspect weights or model metadata",
        "prepare": "prepare weights or a draft model",
        "bind": "bind a draft model to its target",
        "build": "build native components",
        "benchmark": "benchmark a model",
        "calibrate": "calibrate native model settings",
    }

    def __init__(self, commands):
        self.targets = {
            name: commands.add_parser(name, help=summary).add_subparsers(
                dest="target", required=True)
            for name, summary in self.ACTIONS.items()
        }

    def add_parser(self, command, **options):
        if command in ("prepare", "run", "benchmark"):
            action, target = command, "reference"
        elif command == "inspect-weights":
            action, target = "inspect", "weights"
        elif command in ("deepseek-prepare-native", "deepseek-prepare-mtp-native"):
            action, target = "prepare", command.replace("-prepare", "")
        else:
            target, action = command.rsplit("-", 1)
        parser = self.targets[action].add_parser(target, **options)
        parser.set_defaults(command=command)
        return parser


def build_parser():
    parser = argparse.ArgumentParser(prog="mana-engine", description="Local model inference")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("setup", help="install or reuse local inference components")
    actions.add_parser("doctor", help="check installed inference components")
    probe = actions.add_parser("detect", help="identify a local checkpoint from its headers")
    probe.add_argument("model")
    probe.set_defaults(command="detect")
    commands = EngineCommands(actions)
    commands.targets["prepare"].add_parser("auto", help="prepare local Safetensors with progress or --dry-run")
    add_qwen_commands(commands)
    add_minimax_commands(commands)
    add_deepseek_commands(commands)
    add_deepseek41_commands(commands)
    add_hf_commands(commands)
    p = commands.add_parser("inspect-weights", help="inspect weight layout and expert-only slot budgets without loading tensors")
    p.add_argument("model")
    p.add_argument("--ram-mib", type=float, default=8192)
    p.add_argument("--vram-mib", type=float, default=8192)
    p.add_argument("--output", help="write a new versioned descriptor JSON (existing files are not overwritten)")
    p = commands.add_parser("prepare", help="download pinned public model and align expert store")
    p.add_argument("--output", required=True)
    p.add_argument("--repo", default=DEFAULT_MODEL)
    p.add_argument("--revision", default=DEFAULT_REVISION)
    p = commands.add_parser("run", help="live text generation under managed allocation budgets")
    live_arguments(p)
    p.add_argument("--strategy", choices=NAMES, default="all")
    p.add_argument("--prompt", default="The capital of France is")
    p.add_argument("--output", default=str(project_path('runs/single.json')))
    p.add_argument("--trace", default=None)
    p = commands.add_parser("benchmark", help="real six-way ablation with identical output checks")
    live_arguments(p)
    p.add_argument("--prompts", default=str(project_path('configs/prompts.json')))
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--output", default=str(project_path('runs/latest')))
    p = actions.add_parser("replay", help="resource-constrained simulation of a fixed routing trace")
    p.set_defaults(command="replay")
    p.add_argument("trace")
    p.add_argument("--strategy", choices=NAMES, default="all")
    p.add_argument("--ram-cache-mib", type=float, default=32)
    p.add_argument("--gpu-cache-mib", type=float, default=16)
    p.add_argument("--profile", help="live run JSON providing its measured cost model")
    p.add_argument("--output", default=str(project_path('runs/replay.json')))
    from mana_engine.adapters.hf.gguf_cli import add_commands as add_gguf_commands
    add_gguf_commands(commands)
    return parser


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:2] == ["prepare", "auto"]:
        from .prepare import main as prepare_main
        return prepare_main(argv[2:])
    if argv and argv[0] in ("setup", "doctor"):
        from mana_engine.dependencies import main as dependency_main
        return dependency_main(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "detect":
            from .api import detect_model
            print(json.dumps(detect_model(args.model), indent=2))
            return
        if args.command.startswith(("gpt-oss-", "mimo-", "glm-", "minimax-", "deepseek-")):
            from mana_engine.dependencies import managed_worker, run_module, child_env
            if managed_worker(("hf",)):
                import subprocess
                return subprocess.call(run_module("mana_engine", *argv), env=child_env())
        if args.command.startswith("gguf-"):
            from mana_engine.adapters.hf.gguf_cli import run_command
            return run_command(args)
        if args.command.startswith(("gpt-oss-", "mimo-", "glm-", "minimax-fp8-")):
            return run_hf_command(args)
        if args.command.startswith("deepseek41-"):
            run_deepseek41_command(args)
            return
        if args.command.startswith("deepseek-"):
            return run_deepseek_command(args)
        if args.command.startswith("minimax-"):
            run_minimax_command(args)
            return
        if args.command == "inspect-weights":
            from mana_engine.core.weight_adapters import describe_weights
            from mana_engine.core.budget import size_bytes, slot_capacity
            descriptor = describe_weights(args.model)
            result = descriptor.summary()
            result["slot_plan_scope"] = "described blocks only; dense weights, states and workspaces are additional"
            result["ram_slot_plan"] = slot_capacity(descriptor.groups, size_bytes(args.ram_mib, 2**20), "ram")
            result["gpu_slot_plan"] = slot_capacity(descriptor.groups, size_bytes(args.vram_mib, 2**20), "gpu")
            if args.output:
                target = Path(args.output)
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("x", encoding="utf-8") as destination:
                    json.dump(descriptor.to_dict(), destination, indent=2)
            print(json.dumps(result, indent=2))
            return
        if args.command.startswith("qwen-"):
            run_qwen_command(args)
            return
        if args.command == "prepare":
            prepare(args.output, args.repo, args.revision)
            return
        if args.command == "replay":
            profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))["cost_model"] if args.profile else None
            result = replay(args.trace, args.strategy, int(args.ram_cache_mib*2**20), int(args.gpu_cache_mib*2**20), profile)
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result, indent=2))
            return
        with threadpool_limits(limits=2):
            if args.command == "run":
                target = Path(args.output)
                target.parent.mkdir(parents=True, exist_ok=True)
                if args.trace:
                    Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
                result = run_live(args, args.strategy, args.prompt, args.trace)
                target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                print(result["text"])
                print("TTFT %.1f ms | decode %.2f tok/s | expert reads %.1f MiB" %
                      (result["ttft_ms"], result["decode_tokens_per_second"], result["expert_read_bytes"]/2**20))
                print("result: " + str(target.resolve()))
            else:
                if args.repeats <= 0:
                    raise ValueError("repeats must be positive")
                prompts = json.loads(Path(args.prompts).read_text(encoding="utf-8"))
                if not prompts or not all(isinstance(p, str) for p in prompts):
                    raise ValueError("prompts must be a nonempty JSON string list")
                root = Path(args.output)
                root.mkdir(parents=True, exist_ok=True)
                runs = []
                for trial in range(args.repeats):
                    names = list(NAMES)
                    random.Random(trial).shuffle(names)
                    for index, prompt in enumerate(prompts):
                        for name in names:
                            print("trial %d prompt %d strategy %s" % (trial, index, name), flush=True)
                            trace = root / ("trace-%d-%d-%s.jsonl" % (trial, index, name))
                            result = run_live(args, name, prompt, trace)
                            result.update(prompt_index=index, trial=trial, prompt=prompt)
                            runs.append(result)
                            (root / "progress.json").write_text(json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8")
                summaries = write_report(root, runs)
                print(json.dumps(summaries, ensure_ascii=False, indent=2))
                if not all(s["tokens_match_baseline"] for s in summaries):
                    raise ValueError("strategy output mismatch; inspect report before comparing speed")
    except (ValueError, RuntimeError, OSError, MemoryError) as error:
        parser.exit(1, "%s: %s\n" % (parser.prog, error))
