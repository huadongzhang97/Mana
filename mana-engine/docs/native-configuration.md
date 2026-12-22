# Measured native configuration selection

The ordinary execution defaults are unchanged. Calibration evaluates
settings using actual request wall time, not just bandwidth or hit rate.

The [prefill guide](prefill-supply.md) describes automatic decoder bank
reuse, checkpoint budgets and the local cold and warm checks for each
executor family.

`NativeGGUFModel` accepts `execution_overrides={...}`. These overrides apply to
its child process and do not mutate the application's environment. All native
profiles share the same interfaces and controller; performance qualification
must still be done per deployment.

## Qwen4 conversation checkpoints

Local single-GPU Qwen4 chat can keep an active sequence on the device, immutable sequence checkpoints in host memory, and a bounded cache on local disk. A switch looks up the longest exact token prefix of the new conversation and evaluates its suffix. The checkpoint includes attention, recurrent and indexer state. Checkpoints start at 1,024 prompt tokens. The controller periodically checkpoints growing conversations and submits at most one disk write after streaming the first token. Under write pressure it skips a disk copy. The active attention working set still needs to fit the loaded context.

Set these variables before starting the workspace:

| Variable | Default | Purpose |
| --- | --- | --- |
| `MANA_ENGINE_CONTEXT_CACHE_DIR` | `.mana_engine/context-cache` under the user's home | Private directory for local checkpoints. Choose a directory on the desired SSD. |
| `MANA_ENGINE_CONTEXT_RAM_MIB` | 4096 | Upper bound on resident snapshots per loaded model, including any ongoing write. Zero disables snapshot creation and restoration. |
| `MANA_ENGINE_CONTEXT_SSD_MIB` | 8192 | Total file budget across models in that directory. Zero keeps snapshots in RAM only. |

With an explicit workspace RAM budget the loader reserves up to one eighth for checkpoints and can also use the remaining budget beyond the full expert payload. Admission checks available host memory. An oversized checkpoint is skipped. Disk files contain sensitive model state and are kept across model unloads. To erase them, stop all Mana Engine sessions and remove the contents of the dedicated cache directory. The runtime checks the model, worker build, execution settings, token prefix and payload checksum on restore. A miss triggers ordinary prefill. MTP, multiple GPUs, external APIs and other model backends retain their own cache behavior.

Run the conversation-switch and concurrent-write measurement with `python scripts/benchmark_context_cache.py --model MODEL --output NEW_RESULTS_DIRECTORY --ssd SSD_DIRECTORY`. It uses a private temporary cache on that drive. The switch result includes workspace tokenization and ends at the first visible text callback. The write comparison uses the same prompt and state capture in both conditions and includes a file flush for each committed write.

## Mechanism attribution

`MANA_ENGINE_EXPERT_IO_MODE=direct|buffered` selects unbuffered or OS-cached reads
through the same pager, ranges, queues, staging, cache and leases. It also applies
to other tensors using those pager files, such as paged Engram rows. Default is
`direct`. Buffered mode can consume OS file-cache memory beyond the explicitly
managed cache. Compare under the same total physical-memory constraints and
report physical disk reads separately from application-requested bytes. It is
not an implementation of the native llama.cpp mmap executor.

`MANA_ENGINE_EXPERT_PREFETCH=0|1` disables/enables known-demand read-ahead; default
is enabled. Disabling it does not disable all batching or all decode overlap.

Storage feedback masks retain the old meanings (1 concurrency, 2 prefetch,
4 combined retention/placement). New bit 8 isolates retention cost; bit 16
isolates placement cost. Thus 24 combines the two without changing old masks.
They require `MANA_ENGINE_STORAGE_ADAPTIVE=auto`. No new default is enabled.

Factorial analysis reports conditional wall-time effects and interactions.
Concurrent CPU, GPU and I/O timers cannot be added to assign percentages of
total execution. Fixed arithmetic controls and automatic placement experiments
are distinct cohorts. Ownership invariants such as leases cannot simply be
removed to make an unsafe baseline.

## Calibrating and reusing a profile

Use the product API in
`mana_engine.backends.shared.native_configuration`. `calibrate` accepts a model,
base constructor arguments, candidate settings, two training request sequences
and two disjoint validation sequences. Every sequence starts a fresh product
process. Requests within it retain expert caches but clear KV. Pass explicit
`input_ids`, `teacher_ids`, and output `tokens` for reproducible calibration.
Calibration currently requires explicit RAM/GPU cache capacities,
`fixed_ram_budget=True`, `adaptive_ram=False`, and both process quotas. A profile
is not applied when startup can silently choose different capacities. Ordinary
automatic memory planning remains available outside this fixed-contract API.
No AWE or system-memory modifications occur in this API; a caller that applies
physical constraints must maintain and describe them in `resource_contract`.

The module is also executable:

```powershell
python -m mana_engine calibrate gguf --spec calibration.json --output runs/my-calibration
```

Candidate settings may change I/O workers, CPU quota, prefill schedule and
native execution flags. They cannot enlarge memory budgets. Include the
unchanged `default: {}` candidate. Calibration uses normal product execution;
there is no alternate research executor.

The fastest qualified training candidate by total session time is frozen before
validation. It is accepted only if the summed request time in every validation
block improves at least 3%, no individual request, TTFT or decode duration
regresses more than 5%, and at least two blocks complete.
Otherwise selection falls back to the default. The validator does not try the
runner-up using the same held-out data. These conservative thresholds are an
engineering policy, not a statistical confidence interval or global optimum.

`open_calibrated(model, base=..., workload=..., profile=...,
resource_contract=...)` applies a validated profile only when its full identity
matches. Identity includes weight metadata and shard size/mtime/path, native
binary and relevant Python implementation hashes, CPU/platform, total usable physical RAM, GPU UUID/driver,
environment, budgets, workload shape and exact-input reuse pattern.
Teacher-forced calibration does not guarantee a gain on every free-generation
continuation. Use representative request sequences for the intended workload.
Changed model, drive path, build, context or resource contract retains defaults.
The caller must accurately declare and maintain the workload contract; this
API does not monitor changing USB link speed, other processes or OS cache
occupancy during later sessions. Calibration cost is recorded separately and
must be amortized before claiming a net benefit.

`generate()` now reports `delivery_regime`: observed read bytes per interval,
I/O wait fraction and CPU work fraction. These describe supply symptoms rather
than uniquely identifying a causal bottleneck. They are not summed and are not
raw SSD bandwidth. A resident/low-read regime should not be interpreted as an
opportunity for I/O optimization.

Finite logits during tuning are a functional gate, not task-quality equivalence.
CPU/GPU placement changes require separate numerical/quality qualification.
