# MiniMax

The shared GGUF executor uses the eight-expert route. The dedicated
MiniMax adapter and the original FP8 adapter use separate components.

```sh
mana-engine setup --model minimax --format gguf
mana-engine run gguf --model /models/minimax-gguf --tokens 16 --prompt "Name a planet."
mana-engine run minimax --help
mana-engine setup --model minimax --format safetensors
mana-engine run minimax-fp8 --help
```

For the dedicated GGUF adapter build the MiniMax CPU and CUDA extensions
in the [build guide](build.md). Use `mana-engine setup --all` to prepare all
optional paths on a development machine.
