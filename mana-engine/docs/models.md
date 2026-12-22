# Choose a model path

Use the directory containing all shards of one variant. Keep configuration,
tokenizer and tensor index files with original-format weights. Inspect a
checkpoint with `mana-engine inspect weights PATH` before allocating GPU memory.

| Family | GGUF setup target | Other paths |
|---|---|---|
| [Qwen](qwen.md) | `qwen4` or `qwen38` | Prepared Qwen FP8 or BF16 |
| [DeepSeek V4.1 Flash 1214 / 1017](deepseek41.md) | `deepseek41` | Split GGUF, optional matching DSpark Q8_0 |
| [DeepSeek V4](deepseek.md) | `deepseek --format gguf` | Prepared import or Torch reference |
| [GPT-OSS](gpt-oss.md) | `gpt-oss --format gguf` | MXFP4 |
| [MiniMax](minimax.md) | `minimax --format gguf` | FP8 |
| [MiMo and GLM](hf-models.md) | `mimo --format gguf` or `glm --format gguf` | Safetensors |

Pass a target to both `mana-engine setup --model` and `mana-engine doctor --model`.
Use `mana-engine run gguf --help` for the shared GGUF command or the family-specific
commands in the linked guides. Verify the selected format separately when
switching between GGUF and original weights. A worker check only validates
the installed components. Generate a short response to check your weights.
