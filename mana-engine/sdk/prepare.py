"""Prepare local Safetensors for Mana Engine. Progress is per phase, never a fake ETA."""
import argparse
import json
import shutil
import sys
from pathlib import Path

from .backends.shared.native_import import source_binding, receipt_path, resolve_import


def preparation_kind(config):
    family = config.get("model_type")
    quant = config.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return None
    if family in ("qwen4_moe", "qwen4_exp"):
        if not quant:
            return "qwen-bf16"
        if quant.get("quant_method") == "fp8":
            return "qwen-fp8"
    if (family == "deepseek_v4" and config.get("expert_dtype") == "fp4"
            and quant.get("scale_fmt") == "ue8m0"):
        return "deepseek-native"
    return None


def preparation_plan(source, output=None):
    source = Path(source).resolve(strict=True)
    config = json.loads((source / "config.json").read_text("utf-8"))
    kind = preparation_kind(config)
    if not kind:
        raise ValueError("This checkpoint has no supported native conversion.")
    try:
        existing = resolve_import(source)
    except FileNotFoundError:
        existing = None  # A removed cache can be prepared again.
    if existing:
        return dict(kind=kind, ready=True, output=existing["output"],
                    bytes=sum(f["bytes"] for f in existing["files"]))
    binding = source_binding(source)
    size = sum(f[1] for f in binding["files"])
    if not size:
        raise ValueError("No indexed Safetensors weights.")
    # Allow for scratch space as well as the final file. DeepSeek stages its
    # tensors on disk and expands its dense FP8 weights to BF16.
    reserve = (size * (5 if kind == "deepseek-native" else 3) // 2) + (1 << 30)
    if output is None:
        output = source.parent / ".mana-engine-prepared" / (source.name + "-" + receipt_path(source).stem)
    dest = Path(output).resolve()
    if source == dest or dest in source.parents or source in dest.parents:
        raise ValueError("Choose an independent output folder.")
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise ValueError("Output is not empty. Choose another folder or check the earlier import.")
    disk = next(p for p in dest.parents if p.exists())
    return dict(kind=kind, ready=False, output=str(dest), source_bytes=size,
                reserve=reserve, free=shutil.disk_usage(disk).free)


def prepare_model(source, *, reference=None, output=None, python=None, progress=None):
    source = Path(source).resolve(strict=True)
    report = progress or (lambda *args: None)
    report("checking", 0, 0)
    plan = preparation_plan(source, output)
    if plan["ready"]:
        result = resolve_import(source)
    else:
        if plan["free"] < plan["reserve"]:
            raise ValueError("Insufficient disk space. Allow %.1f GiB including temporary files."
                             % (plan["reserve"] / 2**30))
        if plan["kind"] == "deepseek-native":
            from .backends.shared.native_import import prepare_deepseek
            result = prepare_deepseek(source, plan["output"], python, progress=report)
        else:
            if not reference:
                raise ValueError("Choose a GGUF reference from the same Qwen checkpoint.")
            from .adapters.qwen.native_fp8_import import prepare
            result = prepare(source, plan["output"], reference,
                             precision=plan["kind"].split("-")[1], progress=report)
        if resolve_import(source) != result:
            raise RuntimeError("The prepared model did not pass the binding check.")
    report("ready", 1, 1)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Safetensors directory")
    parser.add_argument("--reference", help="Matching Qwen GGUF directory (e.g. Q4_K_XL)")
    parser.add_argument("--output", help="Empty output directory (default: sibling .mana-engine-prepared cache)")
    parser.add_argument("--python", help="Python with DeepSeek converter dependencies")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs and space without writing")
    args = parser.parse_args(argv)
    last = None

    def progress(stage, done, total):
        nonlocal last
        percent = int(100 * done / total) if total else None
        key = (stage, percent if total else done // (1 << 30))
        if key != last:
            last = key
            detail = f" {percent}%" if total else (f" {done / 2**30:.1f} GiB" if done else "")
            print(stage + detail, file=sys.stderr, flush=True)

    try:
        if args.dry_run:
            result = preparation_plan(args.model, args.output)
        else:
            data = prepare_model(args.model, reference=args.reference, output=args.output,
                                 python=args.python, progress=progress)
            result = dict(ready=True, output=data["output"], bytes=sum(f["bytes"] for f in data["files"]))
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, RuntimeError, KeyError, ImportError) as exc:
        parser.exit(1, f"Prepare failed: {exc}\n")


if __name__ == "__main__":
    main()
