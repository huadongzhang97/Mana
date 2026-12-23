# Installing Mana

Use a fresh virtual environment with Python 3.9 or later. The distribution
`mana-workspace` provides the `mana` command and Python module. It requires
`mana-engine==0.1.1`. Install the workspace and engine in the same environment.

## One-step installation

The installer in `mana-workspace/` uses the local `../mana-engine` source by default.
To use another checkout or a matching wheel, pass `--engine PATH`.
Without local sources or an explicit wheel, pip needs a published package.
Run `.\install.ps1` in PowerShell
or `bash install.sh` on Linux. If PowerShell scripts are disabled, use
`python -I install.py`. Use `--no-start` on headless systems. Add
`--model qwen4` for one native backend or `--all` to build all applicable
backends. By default, the workspace starts with on-demand model setup.
The installer adds CMake and Ninja if needed. For local models, install an
NVIDIA driver, a compatible CUDA Toolkit and Visual Studio 2022 Desktop C++
or GCC/G++ first. Activate the environment printed by the installer before
using the commands below.

## Manual installation

The model library and `mana setup --model qwen4` use the same dependency manager.
It checks the CUDA and C++ toolchains first, then installs any required CMake
and Ninja tools under the engine runtime root. Use `mana setup --check --model qwen4`
to check prerequisites without installing anything. For offline builds,
preinstall the tools in your active environment with `python -m pip install "cmake>=3.24,<4" "ninja>=1.11"`.

From `mana-workspace/`, install both packages in one transaction.

```sh
python -m pip install ../mana-engine .
mana platform --help
mana platform
```

A wheel installation needs no Mana Engine checkout. Put both wheels in a directory and run

```sh
python -m pip install ./mana_engine-0.1.1-py3-none-any.whl ./mana_workspace-0.1.1-py3-none-any.whl
```

For an offline install, also supply wheels for the third-party dependencies and add
`--no-index --find-links .` when the dependency wheels are in the current directory.

## Dependency manager

Run `mana setup` from an installed checkout or wheel to add missing Jinja2, regex and Safetensors packages under the runtime root. Standalone releases include these packages. For the standalone CLI substitute `mana-workspace.exe` or `./mana-workspace` for `mana`. The model-specific command installs its own prerequisites, so a separate basic setup is optional.

| Command | Scope |
|---|---|
| `mana setup --model qwen4` | Eight-expert Qwen worker. Use `qwen38` for ten experts or `qwen` for both. Safetensors import uses the same workers. |
| `mana setup --model deepseek41` | DeepSeek V4.1 GGUF and the shared worker used by prepared V4 imports. |
| `mana setup --model deepseek` | V4 Torch path. Use `--format gguf` for the native worker. |
| `mana setup --model glm` | GLM Safetensors and shared native extensions. Also available for `gpt-oss`, `minimax` and `mimo`. |
| `mana setup --model glm --format gguf` | Native GGUF worker only. Use the same flag for GPT-OSS, MiniMax or MiMo. |
| `mana setup --all` | All applicable native profiles and inference extensions including optional CLI components. |
| `mana doctor --model glm` | Verify files and receipts, then import CUDA PyTorch and load the required libraries in a child process. |

`mana doctor` checks all profiles. The command returns a nonzero status when a required component is missing. Both commands accept `--json` and `--dry-run`. A dry run checks files without executing CUDA or installing anything. The full check verifies native worker hashes and tests library loading. It does not run a checkpoint. Checkpoints, imports, agent tools and desktop automation permissions are managed separately.

Run `mana setup --check --all` to detect the first visible NVIDIA GPU, CPU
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

The local setup log is `.mana_engine/setup.log` under `MANA_ENGINE_RUNTIME_ROOT`. Lightweight extras go in `.mana_engine/packages/<Python ABI>`. For Torch, a source install first checks the active environment and the existing local `.torch-deps`. To reuse an independent environment from either distribution, set `MANA_ENGINE_INFERENCE_PYTHON` to its absolute Python executable path. The environment must provide CUDA PyTorch 2.8, NumPy, tokenizers, threadpoolctl, regex, Jinja2 and safetensors. Mana checks this environment without installing into it.

When needed, setup creates `.mana_engine/inference-v1` with Python venv and installs PyTorch 2.8.0 from the CUDA 12.6 wheel index (CUDA 12.8 for compute capability 10.0 and above). This may require several GB of free disk and network access. For a standalone workspace, install a supported 64-bit Python with venv and pip first. Set `MANA_ENGINE_SETUP_PYTHON` to its absolute executable path if it is not on PATH. Mana only selects the new environment after a successful CUDA import and GPU check. Rerun setup after correcting an installation error.

The personal model library exposes the same setup for recognized model IDs. Installation needs a local personal administrator, an idle worker and confirmation in the UI. It never accepts arbitrary packages, executable paths or scripts over HTTP. Refresh the library after using the CLI in a separate process.

## Building a workspace executable

Run `python scripts/build_workspace_binary.py --help` in a build environment with
Mana Workspace, Mana Engine and PyInstaller. The builder obtains
native code, build scripts, model configurations and third-party notices from
the installed Mana Engine distribution. Pass `--runtime-root` pointing to the Mana Engine
runtime with the verified native builds to bundle those workers.
Mana Engine's `docs/build.md` covers CUDA prerequisites and model-specific builds.
Use `python scripts/setup_agent_tools.py` for the optional agent environment.

### Bundle a full workspace

Run on the target OS with the matching Mana Engine version installed. The runtime
must contain all five native profiles and all extension components. Pass
the CUDA library directory prepared as described in the Mana Engine build guide.
The embedding directory must contain `tokenizer.json` and
`onnx/model_quantized.onnx`.

```sh
python scripts/build_workspace_binary.py --runtime-root /path/to/runtime --embeddings /path/to/embeddings --cuda-libs /path/to/libraries --output dist
python scripts/smoke_workspace_release.py --binary dist/mana-workspace --port 0 --require-key
```

On Windows use `dist/mana-workspace.exe`. For a local model check, add
`--model-root PATH --model-name RELATIVE_FOLDER` to the smoke command.
