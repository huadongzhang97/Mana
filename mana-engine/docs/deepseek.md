# DeepSeek V4 Flash

Product entry points use the project's executors. The original safetensors
checkpoint can be imported into the shared native GGUF layer/token loop;
the source files remain unchanged. MXFP4 expert codes and scales are preserved,
and original FP8 dense values are expanded to BF16. This uses GGML model
arithmetic, separately from the explicit Torch QAT reference implementation.

```powershell
python scripts/build_deepseek41.py
python -m mana_engine prepare deepseek-native --model ".\models\DeepSeek-V4-Flash-Safetensors-MXFP4-FP8" --output ".\build\prepared-models\deepseek4-original-native"
python -m mana_engine run deepseek --model ".\models\DeepSeek-V4-Flash-Safetensors-MXFP4-FP8" --ram-gib 32 --vram-gib 12 --context 4096 --cpu-threads 16 --tokens 32
```

The import requires additional disk space and converter dependencies. Both
preparation commands use the current Python interpreter by default. To use a
separate converter environment, pass its interpreter path with `--python`.
A receipt binds the source, tensor layouts and output hash. Subsequent loads
resolve that import. GGUF checkpoints load directly through
`NativeGGUFModel` or Studio. No executor changes the requested quantization.

The shared native path supports bounded SSD experts, native CPU/GPU splitting,
device routing, group-safe prefill, and one active prefix state. RAM/GPU values
set the expert-cache budgets. The loader checks context capacity against
model metadata and available resources.

An independent trained MTP draft is optional:

```powershell
python -m mana_engine prepare deepseek-mtp-native --model ".\models\DeepSeek-V4-Flash-Safetensors-MXFP4-FP8" --output ".\build\prepared-models\deepseek4-mtp\mtp-q8_0.gguf"
python -m mana_engine run deepseek --model ".\models\DeepSeek-V4-Flash-Safetensors-MXFP4-FP8" --mtp-model ".\build\prepared-models\deepseek4-mtp\mtp-q8_0.gguf" --draft-gpu-gib 1 --tokens 32
```

Target and draft experts have independent cache namespaces. Draft experts share
the bounded host store; the draft GPU cache is explicit. Draft quantization does
not change target weights. MTP is off by default.

The independent Torch reference remains available for diagnostic comparisons
and unprepared sources. It has its own 8192-token context limit. Unsupported
native options fail explicitly. DeepSeek V4.1 is a different architecture;
see [its guide](deepseek41.md) for DSpark and checkpoint handling.
