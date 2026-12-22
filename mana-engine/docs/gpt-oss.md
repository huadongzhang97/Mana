# GPT-OSS

Use the four-expert profile for GGUF and the original-weight adapter for
MXFP4 tensors. Keep the original configuration, scales, tokenizer and all
shards together.

```sh
mana-engine setup --model gpt-oss --format gguf
mana-engine run gguf --model /models/gpt-oss-gguf --prompt "Name a planet." --tokens 16
mana-engine setup --model gpt-oss --format safetensors
mana-engine doctor --model gpt-oss --format safetensors
mana-engine run gpt-oss --help
```

The original-weight path uses its own decoder, prefill and graph libraries.
EAGLE is optional and requires compatible draft weights. Build its components
with `mana-engine setup --all` or the individual [build commands](build.md).
