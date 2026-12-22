# Expert delivery

Model adapters map expert tensors to file ranges. The shared native worker
can keep a subset of these ranges in RAM and selected expert rows on the GPU.
Cache budgets cover different allocations from attention state and temporary
compute buffers. Start with automatic sizing and inspect the capacity report
before fixing a limit.

For long prompts the worker can reuse weight and activation space across
chunks. At the transition to decoding, borrowed space returns to the decoder.
[Prefill memory reuse](prefill-supply.md) lists the eligibility rules, split
GPU placement, fallback paths and validation commands.

Use a separate runtime directory for each platform. Direct I/O requires
filesystem support and aligned transfers. A GGUF worker receipt binds
the executable to its source overlay and route width. Rebuild a stale
worker with the model-specific setup command before loading a checkpoint.
