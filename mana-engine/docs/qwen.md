# Qwen text inference

## Qwen4-35B-A3B

The 35B checkpoint has 40 target layers and selects eight of 256 routed experts
per token. Build its eight-expert worker with
`python -m mana_engine build qwen --routed-experts 8`. Qwen3.8-Flash-Next uses the ten-expert build. The loader
selects the worker from the checkpoint metadata. Publisher GGUF files with an
embedded MTP layer use the 40 target layers for cache sizing. Merged attention
and hyper-connection projections share the original quantized shard rows.

Enter the path to your model library when prompted.

```powershell
$models = Read-Host 'Model library path'
$q4 = "$models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL"
$iq2 = "$models/Qwen4-35B-A3B-GGUF/UD-IQ2_XXS"
python -m mana_engine run qwen --model $q4 --prompt "What is two plus two?" --tokens 16
python -m mana_engine run qwen --model $iq2 --prompt "What is two plus two?" --tokens 16
python -m mana_engine prepare qwen-fp8 --model "$models/Qwen4-35B-A3B-FP8" --reference $q4 --output "$models/.mana-engine-prepared/Qwen4-35B-A3B-FP8"
python -m mana_engine prepare qwen-bf16 --model "$models/Qwen4-35B-A3B" --reference $q4 --output "$models/.mana-engine-prepared/Qwen4-35B-A3B"
python -m mana_engine run qwen --model "$models/Qwen4-35B-A3B-FP8" --prompt "What is two plus two?" --tokens 16
python -m mana_engine run qwen --model "$models/Qwen4-35B-A3B" --prompt "What is two plus two?" --tokens 16
```

The native text importer reads the official safetensors and uses a GGUF of the
same checkpoint for tokenizer and graph metadata. It verifies the PLE hash
constants and expert dimensions. BF16 experts retain their original bits.
The official BF16 tensors pack all experts in each layer and concatenate the
gate and up projections inside each expert. The importer splits that row axis
before writing the native gate, up and down banks.
FP8 experts retain their E4M3 codes and per-block scale values. A scale stored
as FP32 is accepted only if its value is exactly representable in the native
block. The published unquantized checkpoint uses BF16.

The Qwen4 chat encoder handles role and tool markers separately from user text.

Use a separate compatible MTP draft with `--mtp --mtp-model PATH`.

## Qwen3.8-Flash-Next

The product runs Qwen GGUF through `native/qwen/gguf` and the pinned GGML model
graph. All entry points resolve the same hashed product build receipt.
The worker performs both the layer loop and token loop natively. It keeps expert
quantization intact and implements bounded SSD reads, host leases, GPU routing,
CPU/GPU expert execution, staged supply, and phase residency inside the project.


Use `mana-engine setup --model qwen38` and `mana-engine doctor --model qwen38`
for a ten-expert checkpoint. Run `mana-engine run qwen --help` for memory,
draft, context and CPU placement options. The same command accepts
the original source folder after a successful import. Keep the
prepared output and its runtime binding together.
