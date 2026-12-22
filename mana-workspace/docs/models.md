# Local model library

Use **Settings > Model settings > Model folders** to add a model library.
Keep numbered shards of one variant in a directory. Keep the original
configuration, tokenizer and index alongside Safetensors weights.
For Qwen FP8 or BF16, prepare an import with the matching GGUF metadata
using the Mana Engine Qwen guide, then select the original directory in Mana.

| Model | Safetensors download | GGUF download |
|---|---|--- |
| Qwen4-35B-A3B | [Original BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/main) · [Official FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/main) | [UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_XXS) · [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) · [UD-Q4_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_M) · [UD-Q5_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q5_K_M) · [UD-Q6_K](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q6_K) |
| Qwen3.8-Flash-Next | [Official FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8/tree/main) | [GSQ-RCO Q2_0](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/Q2_0) · [UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q4_K_XL) · [UD-Q5_K_XL](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/main/UD-Q5_K_XL) |
| DeepSeek-V4-Flash | [MXFP4 / FP8](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main) | [UD-IQ2_M](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF/tree/main/UD-IQ2_M) · [UD-Q4_K_XL](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF/tree/main/UD-Q4_K_XL) · [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF/tree/main/UD-IQ3_XXS) |
| DeepSeek-V4.1-Flash-1214 | — | [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ1_S) · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ2_XXS) · [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ3_XXS) · [UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF/tree/main/UD-IQ3_S) |
| DeepSeek-V4.1-Flash-1017 | — | [UD-IQ1_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ1_S) · [UD-IQ2_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ2_XXS) · [UD-IQ3_XXS](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ3_XXS) · [UD-IQ3_S](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/main/UD-IQ3_S) |
| gpt-oss-20b | [MXFP4](https://huggingface.co/openai/gpt-oss-20b/tree/main) | [Q4_K_M](https://huggingface.co/unsloth/gpt-oss-20b-GGUF/blob/main/gpt-oss-20b-Q4_K_M.gguf) |
| gpt-oss-120b | [MXFP4](https://huggingface.co/openai/gpt-oss-120b/tree/main) | [Q4_K_M](https://huggingface.co/unsloth/gpt-oss-120b-GGUF/tree/main/Q4_K_M) |
| MiniMax-M2.7 | [FP8](https://huggingface.co/MiniMaxAI/MiniMax-M2.7/tree/main) | [UD-IQ2_M](https://huggingface.co/unsloth/MiniMax-M2.7-GGUF/tree/main/UD-IQ2_M) · [UD-Q4_K_M](https://huggingface.co/unsloth/MiniMax-M2.7-GGUF/tree/main/UD-Q4_K_M) |
| MiMo-V2.6-Flash-RL | [MXFP4 / FP8](https://huggingface.co/XiaomiMiMo/MiMo-V2.6-Flash-RL/tree/main) | [GSQ-RCO 3bit](https://huggingface.co/pfeifferj/MiMo-V2.6-Flash-RL-GSQ-RCO-GGUF/blob/main/MiMo-V2.6-Flash-RL-GSQ-RCO-3bit.gguf) · [MXFP4 1/2](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-RL-GGUF/blob/main/MiMo-V2.6-Flash-RL-MXFP4-00001-of-00002.gguf) · [MXFP4 2/2](https://huggingface.co/ggml-org/MiMo-V2.6-Flash-RL-GGUF/blob/main/MiMo-V2.6-Flash-RL-MXFP4-00002-of-00002.gguf) |
| GLM-5.3-Flash | [FP8](https://huggingface.co/zai-org/GLM-5.3-Flash/tree/main) | [UD-Q2_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q2_K_XL) · [UD-Q4_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q4_K_XL) · [UD-Q5_K_XL](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF/tree/main/UD-Q5_K_XL) |

For native GGUF use the model library's setup action or pass the model
target to `mana setup --model`. Use `qwen4`, `qwen38` or `deepseek41`
for those families. For GPT-OSS, GLM, MiniMax or MiMo, select GGUF
explicitly, for example `mana setup --model glm --format gguf`.
Check readiness with the same arguments to `mana doctor`.

## Memory and placement

Open **Workspace settings > Local model memory** to set separate RAM and VRAM
budgets. Leave either on automatic to let Mana Engine choose its capacity. Reload
the model to apply changes. Single-GPU execution is the default. The optional
GGUF layer split distributes layers and expert caches across visible GPUs.
Set `CUDA_VISIBLE_DEVICES` before launching to choose devices. The split path
uses GPU experts. Safetensors and speculative decoding use the single-GPU paths.
