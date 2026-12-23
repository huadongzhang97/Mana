# Mana Engine

English · [简体中文](README.zh-CN.md)

**Run mixture-of-experts language models on your own PC, even when the expert weights exceed GPU memory.**

Mana Engine keeps model weights on your SSD and caches experts in RAM and VRAM. As the model routes tokens to experts, Mana Engine fetches the missing weights and reuses the ones already in memory. You can run a prompt from the command line, embed Mana Engine in Python, or serve a local chat API on Windows and Linux.

Mana Engine works on its own. **Mana Workspace** uses Mana Engine for local inference and adds a model library, chat, agent tools and workflows.

## Install from PyPI

Install [Mana Engine](https://pypi.org/project/mana-engine/) in a virtual environment with 64-bit Python 3.9 or newer.

```sh
python -m pip install mana-engine
mana-engine --help
```

If you installed `mana-workspace`, you already have Mana Engine. Continue with backend setup.

## Run your first prompt

This example uses **Qwen4-35B-A3B GGUF**. Download the weights separately and put all shards of one quantization in the same directory.

| Requirement | What to install |
| --- | --- |
| CPU and storage | x86-64 CPU with AVX2 and FMA, local SSD for weights |
| GPU | NVIDIA GPU, driver and compatible CUDA Toolkit |
| Python | 64-bit Python 3.9+ with pip and venv |
| C++ toolchain | Windows: Visual Studio 2022 with Desktop development with C++ and Windows SDK. Linux: GCC/G++ compatible with CUDA. |

Build and check the Qwen4 backend in the same virtual environment. Setup reuses
working CMake and Ninja installations and downloads missing tools into Mana's
private build environment. Run `mana-engine setup --model qwen4 --check`
to inspect prerequisites without installing anything.

```sh
mana-engine setup --model qwen4
mana-engine doctor --model qwen4
```

Replace the example path below with your GGUF directory.

**Windows · PowerShell**

```powershell
$model = "D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL"
mana-engine run qwen --model $model --prompt "Why is the sky blue?" --tokens 64
```

**Linux · Bash**

```bash
model="$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL"
mana-engine run qwen --model "$model" --prompt "Why is the sky blue?" --tokens 64
```

**Adjust memory use.** Start with automatic sizing. To set expert cache limits for Qwen, pass `--ram-cache-gib` and `--gpu-cache-gib` to `mana-engine run qwen`. Leave room for the context, other weights and temporary buffers.

## Install from source

If you cloned the repository, run these commands from `mana-engine/` as an alternative to the pip installation and backend setup above.

**Windows · PowerShell**

```powershell
.\install.ps1 --model qwen4
.\.venv-mana-engine\Scripts\Activate.ps1
```

**Linux · Bash**

```bash
bash install.sh --model qwen4
source .venv-mana-engine/bin/activate
```

On WSL with a checkout under `/mnt/`, use `source ~/.local/share/mana-engine/.venv-mana-engine/bin/activate` instead. If PowerShell blocks scripts, run `python -I install.py --model qwen4` and use `.\.venv-mana-engine\Scripts\mana-engine.exe` in place of `mana-engine`.

**Build options.** The installer creates a virtual environment and builds the selected backend. Omit `--model qwen4` to build all applicable backends, which may download several GB. Use `--dry-run` to preview, `--no-build` to defer native builds, or `--venv PATH` to choose an environment. [Build guide](docs/build.md)

Downloads resume from partial files. A shard with a failed checksum gets one fresh download. Existing final weights are never overwritten on a failed verification.

## How Mana Engine uses your hardware

- **Three storage tiers.** Set separate RAM and VRAM budgets for expert weights or let Mana Engine size the caches. Mana Engine reads independent ranges concurrently. Requests for the same data share a single read while it is in flight.
- **Long prompts.** On supported paths, Mana Engine groups layers so multiple chunks of a prompt can reuse the same weights. During prefill, it borrows space from the GPU decode cache for weights and intermediate activations, then returns it for generation.
- **CPU and GPU execution.** On supported models, the CPU can compute selected experts while the GPU handles others. The installer detects the GPU architecture and selects CPU kernels for AVX2, AVX-512 or VNNI.
- **Speculative decoding.** Compatible models can use a separate draft model. Mana Engine supports MTP, DSpark, EAGLE3 and DFlash on selected backends.

## Choose a model

Use the same options with `mana-engine setup` and `mana-engine doctor`. For example, run `mana-engine setup --model glm --format gguf` followed by `mana-engine doctor --model glm --format gguf`. The [model guide](docs/models.md) covers other weight formats.

| Model family | GGUF setup options | Other weight formats |
| --- | --- | --- |
| [Qwen4 / Qwen3.8](docs/qwen.md) | `--model qwen4` or `--model qwen38` | Prepared BF16 / FP8 |
| [DeepSeek V4](docs/deepseek.md) | `--model deepseek --format gguf` | MXFP4 import or Torch reference |
| [DeepSeek V4.1 Flash 1214 / 1017](docs/deepseek41.md) | `--model deepseek41` | — |
| [GPT-OSS](docs/gpt-oss.md) | `--model gpt-oss --format gguf` | MXFP4 |
| [MiniMax](docs/minimax.md) | `--model minimax --format gguf` | FP8 |
| [MiMo / GLM](docs/hf-models.md) | `--model mimo --format gguf` or `--model glm --format gguf` | Safetensors |

### When to prepare weights

**GGUF loads directly.** For Qwen4-35B-A3B or Qwen3.8-Flash-Next BF16 / FP8 Safetensors, prepare the weights once using a GGUF reference from the same checkpoint for the layout and tokenizer. For a standalone pip installation, add the conversion dependencies with `python -m pip install "mana-engine[prepare]"`.

```sh
mana-engine prepare auto --model /models/Qwen4-35B-A3B-FP8 --dry-run
mana-engine prepare auto --model /models/Qwen4-35B-A3B-FP8 --reference /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL
```

Keep the original shards and the prepared copy. Mana Engine reuses a valid conversion under the same runtime root. The default output is a sibling `.mana-engine-prepared` directory. Use `--output` to choose an empty directory on another drive.

[DeepSeek V4 MXFP4](docs/deepseek.md) uses the `deepseek-prepare` extra in a separate environment. Pass its interpreter with `--python` and omit `--reference`.

### Optional draft models

For **DeepSeek V4.1 Flash 1214**, use the matching DSpark Q8_0 draft. With your model library in `MANA_ENGINE_MODEL_ROOTS`, run `mana-engine run deepseek41 --revision 1214 --quant UD-IQ2_XXS --dspark`. Omit `--dspark` to run the target alone. [Weight selection and DSpark download](docs/deepseek41.md)

For single-GPU sessions, set `draft_path` and `settings.speculative=true` in the Python session spec. MTP and DSpark take a compatible GGUF file. GPT-OSS 120B Safetensors uses an lmsys EAGLE3 directory. MiniMax M2.7 UD-Q4_K_M GGUF uses an NVIDIA DFlash directory. Both directories need `config.json` and `model.safetensors`. DFlash supports up to 2,048 tokens including output and disables prefix reuse.

## Identify a checkpoint

Run `mana-engine detect "path/to/variant"` on Windows or Linux. It reads headers and shard indexes on the CPU and reports the family, format, architecture, context limit, routing width, native profile and any Prepare step. In the Python example below you can set both `family` and `format` to `"auto"` and point `path` at a single checkpoint directory.

| Family | GGUF architecture | Indexed Safetensors model_type |
| --- | --- | --- |
| Qwen3.8 / Qwen4 | `qwen4exp` (10 / 8 routed experts) | `qwen4_exp`, `qwen4_moe` |
| DeepSeek V4 | `deepseek4` | `deepseek_v4` |
| DeepSeek V4.1 | `deepseek41` | — |
| GPT-OSS | `gpt-oss` | `gpt_oss` |
| MiniMax | `minimax-m2` | `minimax_m2` |
| MiMo | `mimo2` | `mimo_v2` |
| GLM | `glm5-next` | `glm5_next` |

Detection checks structure. The executor checks the actual tensor types, tokenizer and graph on load. Use full weights with a supported layout, including merged fine-tunes. A matching filename or quantization label alone cannot establish compatibility. For Qwen Safetensors, use a matching reference with the same tokenizer when running Prepare.

## Integrate Mana Engine

**Python** · Pass a handler to `with_engine` to reuse a loaded model across requests. Mana Engine releases the session when the handler exits.

```python
from mana_engine import with_engine

spec = {
    "family": "qwen",
    "format": "gguf",
    "path": "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL",
    "settings": {"context": 4096, "cpu_threads": 8},
}

def reply(session):
    messages = [{"role": "user", "content": "What is a cache?"}]
    return session.generate(messages, 64, lambda text: print(text, end="", flush=True))

result = with_engine(spec, reply)
```

**HTTP** · Start a local Qwen server and point your client at `http://127.0.0.1:8000/v1`.

```sh
mana-engine serve qwen --model /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL --host 127.0.0.1 --port 8000
```

Use `GET /v1/models` to list model IDs and `POST /v1/chat/completions` to send messages.

## Documentation

- [Build and troubleshoot](docs/build.md) · [Model guides](docs/models.md) · [Configuration](docs/native-configuration.md)
- [Python SDK and architecture](docs/design.md) · [Expert loading](docs/expert-supply.md) · [Prefill memory reuse](docs/prefill-supply.md)
- [Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [NOTICE](NOTICE) · [Third-party components](THIRD_PARTY_NOTICES.md)
