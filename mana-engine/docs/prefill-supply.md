# Prefill and decoder memory reuse

## Native GGUF

The Qwen, DeepSeek, GPT-OSS, MiniMax, MiMo and GLM workers use the same
capacity planner on Windows and Linux. Prepared Qwen safetensors enter the
same path as their GGUF equivalents. The planner measures aligned layer
ranges from the actual files. A group must fit in the RAM expert cache.
One layer that exceeds that budget rules out grouped execution.

### Scheduling

Automatic prefill looks for a partial GPU expert bank, a chunk width of at
least 512 tokens, at least a quarter of a chunk beyond the first block, up
to four chunks and a bank of at least 2 GiB. It considers the uncached
suffix on a continuation. Explicit `chunk` fixes the graph width.
Eligible automatic 4096-token graphs can grow to 8192. Admission accounts
for a co-resident draft and uses the smallest free-device estimate for
layer splitting. The worker measures the real allocation before serving.
A widened graph that runs out of memory retries at its original width.

| Execution | Prefill ownership |
| --- | --- |
| Fresh target, managed GPU cache, including CPU-assisted decoding | Layer groups hold weights and checkpoint activations together. |
| Live KV prefix, restored context, MTP or DSpark | Token-order streaming keeps recurrent state intact. The target lends payload rows across suffix chunks. The draft consumes each feature batch once with the loan suspended. |
| A layer larger than RAM capacity | Streaming can still reuse GPU payloads. No layer checkpoint is required. |
| Elastic cache | The secondary cache returns its memory before prefill. Borrow only from primary slots. After the handoff, resize the compute workspace and admit secondary slots from measured headroom. |
| Split GGUF layers | Each CUDA backend owns its local slots, stream, event and checkpoint offsets. A cut that cannot fit locally spills to the host. The total checkpoint cap covers all devices. |
| Single chunk, CPU-only, fixed expert layers or fully resident GPU placement | No multi-chunk loan. There is no repeated chunk to exploit or no paged decoder bank to borrow. |

A final tail of 32 tokens or fewer runs after all loans return. At least
two larger chunks must precede that tail. Split placement retains its
target-only, GPU-expert contract. Speculative and elastic modes keep their
separate cache owners. Explicit `none` disables the new scheduling path.

### Memory lifetime

* **Ownership.** The worker fences the backend and exports any stale slot
  map. A cold cache can lend its payload rows, keeping padding private.
  The Qwen pager can retire the loan by layer range. A warm cache lends
  only its last quarter of slots. Their lookup entries are hidden until
  their immutable encoded weights have been restored from the pager.
* **Weights and checkpoints.** Repeated projections can read from the
  borrowed rows. Boundary activations and mutable roots have disjoint
  per-chunk slices. A tensor that does not fit goes to host storage.
  The worker packs spilled roots into one host allocation per chunk. It
  reuses that allocation after restore when the next boundary has the
  same byte count. It releases the old allocation before resizing. CUDA
  sources use portable pinned memory when available. A pin allocation
  failure keeps the remaining allocations pageable for this request.
  A nonblocking CUDA stream and events order uploads before consumption.
  A grouped graph gives the banks back after its last restore. Streaming
  retires them before the first mutable slot lookup or at the end of prefill.
  Prefill admission updates both directions of the host slot map so that
  replacement cannot leave an expert mapped to another expert's bytes.
* **Budgets.** The checkpoint limit counts host and GPU tensors together.
  Automatic sizing uses a 1 GiB base and can grow to 4 GiB within spare
  host capacity, accounting for the expert budget and RAM reserve. With
  process quotas the base stays at 1 GiB. Explicit `activation_gib` takes
  precedence. The Qwen and DeepSeek V4.1 CLIs expose it as
  `--activation-gib`. If checkpoints exceed the limit in automatic mode the worker
  clears partial state and processes the prompt sequentially before emitting
  any tokens. An explicit grouped request surfaces the error instead.
* **Supply.** Known routes submit related projections to the bounded I/O
  pool. In-flight reads coalesce. A grouped worker can also protect
  ranges from the next group in spare RAM. The prefetch fraction normally
  tracks the wait at successive group boundaries. Faster device checkpoints
  can shorten the time available for I/O even if demand stays high. For a
  cold loan with four nearly full chunks (at least 3.7 chunk widths, 12,288
  tokens and a width of at least 2,048), the worker keeps full coverage
  whenever the aligned next group fits beside all protected ranges.
  This applies to progressive and bulk loans. For split placement the worker
  checks the active device loans and keeps feedback control if any is warm.
  The decision is local to each boundary and never raises the RAM limit.
  A device hit never cancels a required CPU read.

Use `prefill_schedule="reuse"` to test a compatible multi-chunk request
or `"capacity"` for grouped execution without a bank loan. The native
result exposes `joint_schedule.residency` and `joint_schedule.read_ahead`.
Inspect `ownership`, `loan_bytes`, `weight_hits`, `device_checkpoint_bytes`,
`host_checkpoint_saved_bytes`, `restored_slots` and `restored_bytes`.
A warm loan can return zero occupied slots if the reserved tail was empty.
`avoided_upload_bytes` counts payload hits. Restoration traffic and disk
traffic are separate quantities.

## Original-weight executors

The layer-major Torch windows for GPT-OSS, MiniMax, MiMo and GLM share
each routed expert across microblocks. The attention residuals and routed
outputs occupy disjoint slices of idle rows through the FFN reduction.
The next layer consumes independent outputs. Original DeepSeek V4 uses a
single prompt pass with mutable compressed attention state. Its optimized
Torch path shares a lease between the HC residual and the gather buffer.
There is no cross-chunk graph checkpoint in this path. The ordinary multi-token MiniMax,
DeepSeek, GLM and MiMo loops also reuse a gather buffer within a layer.
Single-token decode retains its original kernels. A free row reduces cache
admission capacity until it returns. A populated row needs a pinned
host mirror, a different owner layer and no outstanding consumer. The
reduction finishes before restoration. Insufficient room or a fully
resident bank keeps the ordinary tensor allocator. Look for
`prefill_loan_peak_bytes`, cumulative `prefill_boundary_bytes` and
`prefill_loan_restored_bytes` in store stats.

GPT-OSS native GPU prefill with tail retention defaults to a window of up
to 512 tokens in 128-row blocks. A matching historical prior is optional.
Use `--no-prefill-reuse` for the ordinary GPT path. An explicit `--chunk`
overrides window sizing. MiniMax, MiMo and GLM accept `--prefill-window 0`.

## Controls and local checks

- `MANA_ENGINE_PREFILL_REUSE=0` disables automatic borrowing and graph widening.
- `MANA_ENGINE_PREFILL_SNAPSHOTS=auto` uses the native device slices first.
  `pinned` and `pageable` keep snapshots on the host and leave the bank
  available to weights at the same group boundaries. Inspect
  `joint_schedule.execution` for `pinned_snapshot_peak_bytes`,
  `pinned_snapshot_live_bytes`, `host_slice_reuses` and `pin_fallbacks`.
  These controls apply to grouped native graphs on both operating systems.
- `MANA_ENGINE_PREFILL_AHEAD=0` disables cross-group read-ahead. Set it to `1` to
  exercise the path on shorter grouped requests with available RAM.
- `MANA_ENGINE_PREFILL_FULL_WINDOW=0` restores wait-based sizing even when full
  coverage fits. The default is enabled. It cannot enable read-ahead by itself.
  In `joint_schedule.read_ahead`, `fractions` reports the selected fractions
  before the RAM cap and `full_window_overrides` counts suppressed reductions.
- `MANA_ENGINE_PREFILL_PIPELINE=0` disables known-route read-ahead.
- `MANA_ENGINE_PREFILL_GPU_FILTER=0` keeps GPU hits in known-route read-ahead.

Build the relevant workers using the [build guide](build.md). For
same-toolchain Linux builds, `MANA_ENGINE_SHARE_NATIVE_OBJECTS=1` allows sharing
the verified common archive after building the shared profile.

```sh
python -m unittest tests.test_prefill_residency
python scripts/check_prefill_residency.py --chunk 512 --mode auto --ram-gib 8 --gpu-gib 4 /path/to/model
```

The second command loads local weights and compares three short passes
with fixed input and continuation IDs. It checks expert copy integrity,
GPU cache and checkpoint use, warm restoration and all three sampled
logit rows against the capacity control. Choose a RAM budget that fits
at least one aligned layer and a partial GPU cache. This is a correctness
check. For timing, use real prompts with copy verification disabled.

- `--chunks 3 --read-ahead` checks that the worker issued reads for the next
  group. Use a host cache with space for at least two layers.
- `--snapshots pinned` or `--snapshots pageable` checks the corresponding
  host placement and verifies release at the final boundary.
- `--chunk 512 --mode auto --fallback` sets a one-byte checkpoint budget
  for one request, verifies sequential fallback and checks the next request
  on the same worker.
- `--cpu 2` runs a fresh control worker with the same sequence of requests.
  It compares cold with cold and warm with warm. A cached expert can move
  from CPU to GPU between requests, changing its arithmetic. Both per-state
  hashes and the cold/warm comparison are printed.

[More on decode, cache handoff and allocation reuse](expert-supply.md).

### Route verification

Run these from a source checkout with local model paths. Each invocation
compares two workers on the same inputs and checks real expert copies,
generated IDs, full sampled logit rows and the expected memory path.

```sh
python scripts/check_prefill_routes.py MODEL --prefix --auto --chunk 512
python scripts/check_prefill_routes.py QWEN --mtp MTP --warm
python scripts/check_prefill_routes.py DEEPSEEK41 --dspark DSPARK --ram-gib 9
python scripts/check_prefill_routes.py QWEN4 --elastic 256 --chunk 1024 --auto --warm
python scripts/check_prefill_routes.py MODEL --split --auto --chunk 512 --warm
```

The split check requires payload hits on at least two physical GPUs by
default. Passing `--min-devices 1` exercises the split code on one device.
The native `mana_engine41-joint-state-test` with `MANA_ENGINE_TEST_TINY_CUDA=1` tests
two backend allocations and separate streams on the available devices.
