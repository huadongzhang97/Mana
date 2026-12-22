# Third-party components

Mana Engine contains scheduling, storage, execution and serving
code, and uses upstream components. Model graphs and base quantized arithmetic
are not claimed as original Mana Engine inventions.

## Current native GGUF product

- The current Qwen, Qwen-8, shared, route-4 and route-8 build profiles use the pinned
  llama.cpp/GGML model-support source recorded in `native/deepseek41/patch.py`
  and its build receipts. `scripts/build_qwen.py` invokes the same product
  builder with the Qwen profile. Current overlays are in
  `native/deepseek41/` and `native/qwen/gguf/`; their shared host-cache and
  phase-residency includes are compiled by all five profiles.
- Preserve the GGML/llama.cpp MIT notice in
  `native/deepseek41/LICENSE.upstream.txt` and notices in the reused source
  headers. Mana Engine implements its paging, demand delivery, caching, scheduling,
  and eviction-safe execution extensions around that foundation.
- Native GGUF CLI and workspace execution require a matching Mana Engine build.
  A missing or stale product build is an error.
- Dedicated original-weight importers, reference paths and shared quantized
  kernels have their own dependency boundaries. Preserve notices in `native/hf/`,
  `native/minimax/` and the associated source headers.

## Format compatibility and design credits

The expert index reader recognizes the v3 and v4 file headers used by Strata.
The GPT-OSS adapter draws on Strata's design for publishing routes and
servicing CPU work. Neither requires an external executor or packer.

Python dependencies, CUDA, compilers and model weights have separate terms.
The Qwen4 text chat protocol encoder in `adapters/qwen/qwen4_chat.py`
is adapted from Qwen's Apache-2.0 release, with a Python 3.9 typing adjustment.
Source: https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/4d35041fcd017a5608bd83bb65388757919d029c/encoding_qwen4.py
No model weights, credentials, compiled DLLs or third-party environments are
part of the source repository. Mana Engine's original code is licensed under
[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for project attribution.
Third-party components retain their respective terms.

Version pins, source overlays and build manifests describe provenance. They do
not replace upstream licenses. Preserve bundled notices when redistributing
applicable source or builds.
