# Building executors

From a trusted checkout, run `.\install.ps1` on Windows or `bash install.sh`
on Linux. This creates an isolated Mana Engine environment, checks Python packages
and builds the native backends supported by your CPU. The installer adds
CMake and Ninja if needed. Model weights, the NVIDIA driver, the CUDA Toolkit
and the host C++ compiler are separate prerequisites.

For a smaller install, add `--model qwen4` or `--no-build`. Use `--venv PATH`
to choose the virtual environment. After setup, activate the environment
printed by the script to expose the CLI and any locally installed build tools.
Run `python -I install.py` if PowerShell script execution is disabled.
A developer installation with `python -m pip install -e .` also works.

## Dependency manager

For GGUF and other builds that use CMake, model setup checks for CMake 3.24+
and Ninja after checking CUDA and the host compiler. It installs missing or
unusable tools in a private venv under `.mana_engine/build-tools/` in the
runtime root. Only the build processes use its PATH. No administrator access
is needed for this step. `--check` reports missing tools without installing them.
For offline builds, install the tools ahead of time in the active environment.

Run `mana-engine setup` from an installed checkout or wheel to add missing Jinja2, regex and Safetensors packages under the runtime root. The model-specific command installs its own prerequisites, so a separate basic setup is optional.

| Command | Scope |
|---|---|
| `mana-engine setup --model qwen4` | Eight-expert Qwen worker. Use `qwen38` for ten experts or `qwen` for both. Safetensors import uses the same workers. |
| `mana-engine setup --model deepseek41` | DeepSeek V4.1 GGUF and the shared worker used by prepared V4 imports. |
| `mana-engine setup --model deepseek` | V4 Torch path. Use `--format gguf` for the native worker. |
| `mana-engine setup --model glm` | GLM Safetensors and shared native extensions. Also available for `gpt-oss`, `minimax` and `mimo`. |
| `mana-engine setup --model glm --format gguf` | Native GGUF worker only. Use the same flag for GPT-OSS, MiniMax or MiMo. |
| `mana-engine setup --all` | All applicable native profiles and inference extensions including optional CLI components. |
| `mana-engine doctor --model glm` | Verify files and receipts, then import CUDA PyTorch and load the required libraries in a child process. |

`mana-engine doctor` checks all profiles. The command returns a nonzero status when a required component is missing. Both commands accept `--json` and `--dry-run`. A dry run checks files without executing CUDA or installing anything. The full check verifies native worker hashes and tests library loading. It does not run a checkpoint. Checkpoints, imports, agent tools and desktop automation permissions are managed separately.

Run `mana-engine setup --check --all` to detect the first visible NVIDIA GPU, CPU
instructions, compiler and Toolkit without installing anything. Select a GPU
with `CUDA_VISIBLE_DEVICES` before running the command. A numeric
`MANA_ENGINE_CUDA_ARCH` override must match that device. The build checks the
architectures supported by nvcc before compiling. For multiple toolkits,
set `CUDACXX` to the nvcc executable. Use `MANA_ENGINE_TORCH_CUDA_HOME` to select
a separate toolkit directory for extensions. On Windows, `MANA_ENGINE_VCVARS64`
can select a specific vcvars64.bat. On Linux, Mana Engine checks the GCC limit
in CUDA headers and looks for a compatible compiler. Set `CC`, `CXX` and
`CUDAHOSTCXX` for an explicit toolchain.

Use an x86-64 host with AVX2 and FMA. On Windows and Linux, Mana Engine builds
HF CPU experts (OpenMP and persistent team), EAGLE3 CPU projections,
MiniMax K-quant experts and the prepared IQ1_S dot product on AVX2.
Auto mode enables AVX-512 and VNNI optimizations when available.
GPU paths still require CUDA.

To test the AVX2 build on a newer CPU, set `MANA_ENGINE_CPU_ISA=avx2` before
setup and keep it set during verification. Unset it or use `auto` and
rerun setup to restore automatic selection. This option applies to Mana Engine
builds. Third-party libraries such as PyTorch select their own kernels.
Build receipts track the target,
source, toolchain and output hashes. Rerun setup after changing hardware,
toolkits or source files. Use a separate `MANA_ENGINE_RUNTIME_ROOT` for each OS.

The local setup log is `.mana_engine/setup.log` under `MANA_ENGINE_RUNTIME_ROOT`. Lightweight extras go in `.mana_engine/packages/<Python ABI>`. For Torch, a source install first checks the active environment and the existing local `.torch-deps`. To reuse an independent environment from either distribution, set `MANA_ENGINE_INFERENCE_PYTHON` to its absolute Python executable path. The environment must provide CUDA PyTorch 2.8, NumPy, tokenizers, threadpoolctl, regex, Jinja2 and safetensors. Mana Engine checks this environment without installing into it.

When needed, setup creates `.mana_engine/inference-v1` with Python venv and installs PyTorch 2.8.0 from the CUDA 12.6 wheel index (CUDA 12.8 for compute capability 10.0 and above). This may require several GB of free disk and network access. Set `MANA_ENGINE_SETUP_PYTHON` to its absolute executable path if it is not on PATH. Mana Engine only selects the new environment after a successful CUDA import and GPU check. Rerun setup after correcting an installation error.

## Windows

Install Visual Studio 2022 with Desktop development with C++, the Windows
SDK and a CUDA Toolkit compatible with the GPU and MSVC compiler.
For advanced builds, the underlying entry points are listed below.

| Path | Build scripts |
|---|---|
| Qwen3.8 | `scripts/build_qwen.py` |
| Qwen4 | `scripts/build_deepseek41.py --profile qwen8` |
| DeepSeek V4.1 | `scripts/build_deepseek41.py` |
| DeepSeek V4 GGUF / original-weight import | `scripts/build_deepseek41.py` |
| DeepSeek V4 explicit Torch reference | `scripts/build_deepseek.py` |
| MiniMax / MiMo / GLM GGUF (top-8) | `scripts/build_deepseek41.py --profile route8` |
| GPT-OSS GGUF (top-4) | `scripts/build_deepseek41.py --profile route4` |
| Shared HF | `scripts/build_hf.py`, `scripts/build_hf_cpu.py`, `scripts/build_hf_cpu_team.py`, `scripts/build_hf_native.py`, `scripts/build_decode_runtime.py` |
| GPT-OSS native | Shared HF plus `scripts/build_hf_decoder.py`, `scripts/build_hf_prefill.py`, `scripts/build_gpt_graph_kernels.py` |
| GPT-OSS EAGLE (optional) | `scripts/build_gpt_eagle.py` |
| GLM latent KV | Shared HF plus `scripts/build_glm.py` |
| Small reference executor | `scripts/build_cuda.py` |

Each entry is invoked with `python`. Relevant PyTorch adapters can use
`scripts/setup_torch.py`; inspect that script's pinned version and available
disk space before downloading dependencies.

Qwen and DeepSeek V4.1 builders fetch pinned upstream source and apply the
project integration. Source, output hashes and revision metadata are recorded
under the runtime `build/` directory. No separate checkout of llama.cpp
is required.

## Linux and WSL2

Use a CUDA-capable NVIDIA GPU, GCC/G++ and a CUDA toolkit
compatible with your driver and host compiler. The HF persistent decoder uses
`cudaGetDriverEntryPointByVersion` and requires toolkit headers with this API. The local Ubuntu 24.04 / RTX 3090 build used
GCC 12 and CUDA 12.6 for these extensions. Install a CUDA-enabled PyTorch in
the same Linux virtual environment for the Torch and original-weight adapters.

After activating the installed environment, check the reported target, build
and verify. When using WSL, keep native build outputs on its Linux filesystem.

```bash
export MANA_ENGINE_RUNTIME_ROOT="$HOME/mana-engine-linux"
export MANA_ENGINE_MODEL_ROOTS="$HOME/models:/srv/shared-models"
mana-engine setup --check --all
mana-engine setup --all
mana-engine doctor --all
```

The shared profile serves DeepSeek. The qwen and qwen8 profiles serve ten- and
eight-expert Qwen routes respectively. Four- and eight-expert GGUF models use
route4 and route8. Use the architecture-specific scripts in the table for the
other paths. The project loads Linux shared objects from the runtime directory.
A WSL checkout on a mounted Windows drive defaults to `~/mana-engine-linux` so Windows
and Linux keep separate build receipts. Set the model roots to native paths
on bare-metal Linux. Existing weights can be shared across both systems.
Use Linux paths for explicit model arguments. For example, on this WSL host:

```bash
source .venv/bin/activate
mana-engine run qwen --model "$HOME/models"/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL --context 256 --prefill 64 --tokens 4 --prompt "Name a planet."
```

Direct reads require a filesystem and block alignment that support `O_DIRECT`.
Linux managed host caches reserve virtual address space and make more pages accessible as the cache grows. The kernel charges resident pages as they are touched.
Explicit native-process limits use a systemd user session and delegated cgroup
v2 memory/swap controllers. Linux charges the cgroup for memory including file
cache. Compare these counters with the experiment's intended budget before
comparing system-level performance.

## One product build

Qwen specialization and shared GGUF build receipts live in `build/qwen-gguf`
and `build/deepseek41`. The Qwen builder ensures its shared arithmetic libraries
come from the current product build, then recompiles all owners of its top-10
mailbox ABI. No timestamped experiment library is a build input. CLI, serving
and new experiment callers reject stale source or binary hashes.

All five profiles share the request, prefill, decode and rollback loop in
`native/deepseek41/runner.cpp`. Specialized objects retain each architecture's
route width. The build probes the exact MSVC compiler's include-report prefix,
so header and model changes invalidate the appropriate objects even on localized
Windows installations. Source fingerprints and executable hashes are checked
before launch. For cold and warm CUDA checks after a build, see
[Prefill and decoder memory reuse](prefill-supply.md).

Qwen FP8 and DeepSeek V4 original-weight imports, plus independent trained MTP
drafts, are prepared by product commands documented in the family guides.
They do not invoke external executors. Full long-context and task-quality
qualification of the replacement paths remains separate from short correctness
checks. Original attribution/license records are retained.

## Installed wheel

The Mana Engine wheel includes native sources and builders in `mana_engine/_assets/`. Find the installed
build directory with:

```python
from mana_engine.layout import project_path
print(project_path("scripts"))
```

Run the chosen script with the interpreter that has Mana Engine installed. Set
`MANA_ENGINE_RUNTIME_ROOT` to a writable data location for compiled outputs.
This distribution is source-complete, not a prebuilt CUDA binary distribution.

## Prebuilt runtime and packaging

Each platform ZIP targets the CPU instructions and CUDA architecture of its
build host. For other hardware, use the source installer. In an activated
Python environment, run the following from the extracted directory.

```sh
python -m pip install "./mana_engine-0.1.1-py3-none-any.whl[runtime]"
```

The `runtime` extra installs the lightweight dependencies for all profiles.
For Torch backends, select a compatible environment with
`MANA_ENGINE_INFERENCE_PYTHON` or let setup provision one. Run
`./mana-engine setup --all` and `./mana-engine doctor --all` on Linux, or
`.\mana-engine.cmd setup --all` and `.\mana-engine.cmd doctor --all` on Windows.
These launchers set the runtime root and library search path for one
invocation. For Python API use, set these variables in your shell.

```powershell
$env:MANA_ENGINE_RUNTIME_ROOT = (Resolve-Path ./runtime).Path
$env:PATH = "$env:MANA_ENGINE_RUNTIME_ROOT/bin;$env:PATH"
```

```sh
export MANA_ENGINE_RUNTIME_ROOT="$PWD/runtime"
export LD_LIBRARY_PATH="$MANA_ENGINE_RUNTIME_ROOT/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

To create a release, build on each target operating system in a clean
checkout with the build requirements and Python `build` package installed.
Use `mana-engine setup --all` or the scripts above to populate the runtime first.

```sh
python -m build
python -m mana_engine.release --output dist --wheel dist/mana_engine-0.1.1-py3-none-any.whl --cuda-libs /path/to/runtime-libraries
```

On Windows, supply the CUDA 12 DLL folder containing cudart, cublas and
cublasLt. On Linux, place libcudart.so.12, libcublas.so.12, libcublasLt.so.12
and libgomp.so.1 in the supplied folder. Symlinks are supported.
The packager checks the wheel against the source tree and checks all
five worker receipts and all required extension files. Use a fresh
runtime root for a new toolchain or CPU target.
