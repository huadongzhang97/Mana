# MiMo and GLM

For original Safetensors checkpoints, point the adapter at the directory
containing the tensor index, numbered shards, tokenizer and configuration.

```sh
mana-engine setup --model glm --format safetensors
mana-engine doctor --model glm --format safetensors
mana-engine run glm --help
mana-engine run mimo --help
```

Use `--model mimo` in the setup and doctor commands for MiMo. Both use the
shared native decode components. GLM additionally loads the latent KV library.
For GGUF use the eight-expert worker instead.

```sh
mana-engine setup --model glm --format gguf
mana-engine run gguf --model /models/glm-gguf --prompt "Name a planet." --tokens 16
```
