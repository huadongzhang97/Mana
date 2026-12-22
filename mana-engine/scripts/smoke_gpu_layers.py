"""Compare the GGUF layer-split path to one GPU on the same host and prompt."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mana_engine.backends.shared.gguf_runtime import NativeGGUFModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--min-devices", type=int, default=2)
    parser.add_argument("--gpu-gib", type=float, default=2.0, help="Total expert cache budget")
    args = parser.parse_args()
    if args.min_devices < 1:
        parser.error("--min-devices must be positive")
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("single", "layer"):
            with NativeGGUFModel(args.model, gpu_mode=mode, context=256, chunk=64,
                                 cpu_experts=0, optimization="manual", prefill_schedule="none",
                                 ram_gib=2, gpu_gib=args.gpu_gib, expert_preload="off",
                                 output_dir=tmp) as model:
                devices = model.gpu_cache_plan.get("devices", [])
                if mode == "layer":
                    if len(devices) < args.min_devices or any(d["layers"] <= 0 for d in devices):
                        raise RuntimeError(f"Insufficient participating devices: {devices}")
                result = model.generate("The capital of France is", raw=True, tokens=8,
                                        force_tokens=True, prefix_cache=False, verify_expert_copies=True)
                verified = result["after"]["verified_gpu_bytes"]
                if verified <= 0 or len(result["generated_ids"]) != 8:
                    raise RuntimeError(f"{mode}: missing verified uploads or incomplete generation")
                results[mode] = dict(devices=devices, ids=result["generated_ids"], verified_bytes=verified)
    print(json.dumps(results, indent=2))
    if results["single"]["ids"] != results["layer"]["ids"]:
        raise SystemExit("Greedy output IDs diverged for this fixture.")


if __name__ == "__main__":
    main()

