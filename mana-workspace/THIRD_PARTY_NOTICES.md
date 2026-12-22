# Third-party components

Mana provides the workspace, agent tools and model management. Mana Engine supplies
the inference runtime and native components.

## Chinese interface fallback

`platform/static/mana-ui-sc.woff` is a renamed, regular-weight subset of
[Noto Sans SC](https://github.com/notofonts/noto-cjk), version 2.04.
© 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.
The font is distributed under the SIL Open Font License 1.1. See
`OFL-Mana-UI-SC.txt`. It covers Chinese interface text on browsers without
local CJK fonts. User documents and model output may require system fonts.

## Local search

The full workspace includes the quantized ONNX model and tokenizer from
[Xenova/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2)
for local document search.

## Current native GGUF product

Paths beginning with `mana-engine/` refer to the engine directory at the root of this repository. The application bundles its notices when packaging inference components.

- The current Qwen, Qwen-8, shared, route-4 and route-8 build profiles use the pinned
  llama.cpp/GGML model-support source recorded in `mana-engine/native/deepseek41/patch.py`
  and its build receipts. `mana-engine/scripts/build_qwen.py` invokes the same product
  builder with the Qwen profile. Current overlays are in
  `mana-engine/native/deepseek41/` and `mana-engine/native/qwen/gguf/`; their shared host-cache and
  phase-residency includes are compiled by all five profiles.
- Preserve the GGML/llama.cpp MIT notice in
  `mana-engine/native/deepseek41/LICENSE.upstream.txt` and notices in the reused source
  headers. Mana Engine implements its paging, demand delivery, caching, scheduling,
  and eviction-safe execution extensions around that foundation.
- Native GGUF CLI and workspace execution require a matching Mana Engine build.
  A missing or stale product build is an error.
- Dedicated original-weight importers, reference paths and shared quantized
  kernels have their own dependency boundaries. Preserve notices in `mana-engine/native/hf/`,
  `mana-engine/native/minimax/` and the associated source headers.

## Format compatibility and design credits

The expert index reader recognizes the v3 and v4 file headers used by Strata.
The GPT-OSS adapter draws on Strata's design for publishing routes and
servicing CPU work. Neither requires an external executor or packer.

Python dependencies, CUDA, compilers and model weights have separate terms.
The Qwen4 text chat protocol encoder in `mana-engine/adapters/qwen/qwen4_chat.py`
is adapted from Qwen's Apache-2.0 release, with a Python 3.9 typing adjustment.
Source: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/encoding_qwen4.py
No model weights, credentials, compiled DLLs or third-party environments are
part of the source repository. Mana's original code is licensed under
[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for project attribution.
Third-party components retain their respective terms.

Version pins, source overlays and build manifests describe provenance. They do
not replace upstream licenses. Preserve bundled notices when redistributing
applicable source or builds.

## Model publisher logos

The model library bundles six SVG marks from
[Lobe Icons](https://github.com/lobehub/lobe-icons), package
`@lobehub/icons-static-svg` version 1.107.0. The sprite in
`platform/static/model-brands.svg` includes the upstream MIT license.
Brand marks identify the respective model publishers.
