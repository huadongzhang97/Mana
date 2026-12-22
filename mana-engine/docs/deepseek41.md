# DeepSeek V4.1 Flash 1214 and 1017

Both revisions use the same six-expert GGUF worker. Download one complete
variant from [1214](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF)
or [1017](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF).
Keep all numbered shards together, including the small first shard.
No conversion is needed.

```sh
mana-engine setup --model deepseek41
mana-engine doctor --model deepseek41
mana-engine inspect deepseek41 --model /models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS
mana-engine run deepseek41 --model /models/DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS --tokens 16
```

## Select a model from a library

Set `MANA_ENGINE_MODEL_ROOTS` to your model library directory. Mana Engine recognizes
Mana downloads such as `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, the nested
layout above and the older `DeepSeek-V4.1-Flash-1017-GGUF-UD-IQ2_XXS` layout.

```sh
mana-engine inspect deepseek41 --revision 1214 --quant UD-IQ2_XXS
mana-engine run deepseek41 --revision 1214 --quant UD-IQ2_XXS --tokens 16
```

Without `--model`, Mana Engine looks for the selected quantization in 1214 first,
then 1017. Use `--revision` to require one version. The supported shortcuts
are `UD-IQ1_S` (default), `UD-IQ2_XXS`, `UD-IQ3_XXS` and `UD-IQ3_S`.

## Optional DSpark draft

From the Mana Engine checkout, use the active Mana Engine Python environment. The script
downloads the Q8_0 file for the specified revision and verifies its size
and SHA-256. Add `--dry-run` to preview the destination or `--library PATH`
to share the file with Mana under `.drafts/DeepSeek-V4.1-Flash-1214/DSpark/`.

```sh
python scripts/download_deepseek41_dspark.py --revision 1214
mana-engine run deepseek41 --revision 1214 --quant UD-IQ2_XXS --dspark --tokens 16
```

Use `--revision 1017` on both commands for 1017. A draft is shared across
quantizations of one revision. To specify a file directly, replace
`--dspark` with `--dspark-model PATH`. Use single-GPU placement and leave
DSpark off for the first target-only run.

Set the expert caches independently with `--ram-cache-gib` and
`--gpu-cache-gib`. Leave room for dense weights, attention state,
working buffers, draft weights and verification state.
See [prefill memory reuse](prefill-supply.md) for target and draft lifetimes.
