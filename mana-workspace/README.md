# Mana Workspace

<img src="docs/brand/mana.png" width="88" height="88" alt="Mana">

English · [简体中文](README.zh-CN.md)

Mana Workspace is a personal AI workspace for Windows and Linux. Chat with a model,
give an agent access to a project folder, search your documents and run
workflows. [Mana Engine](docs/engine.md) handles local inference across SSD, RAM and GPU memory.

![Mana model library with available models and download options](docs/brand/library.png)

## Open the workspace

Run the installer from the `mana-workspace/` directory with 64-bit Python 3.9+,
pip and venv. It creates a virtual environment, installs Mana with its
platform and agent dependencies, and starts the local workspace.

| Platform | Install and start | Start later |
| --- | --- | --- |
| Windows PowerShell | `.\install.ps1` | `.\.venv-mana\Scripts\mana.exe platform` |
| Linux | `bash install.sh` | `.venv-mana/bin/mana platform` |

The installer uses the bundled `../mana-engine` sources. For a separate
installation, pass a trusted source directory or wheel with `--engine PATH`.
Use `--no-start` for installation only. On WSL under `/mnt/`, the default
environment is `~/.local/share/mana/.venv-mana`.

Open the local URL printed in the terminal. For local inference, install the
NVIDIA driver, CUDA Toolkit and C++ tools. Select a model in the library to
set up its Mana Engine backend, or add `--model qwen4` to the installer. Mana Engine selects
the GPU target and CPU instructions and reuses compatible builds. See
[local builds and prerequisites](docs/build.md). Model weights are separate.

1. Open **Settings → Model settings → Model folders** and add a directory.
2. In **Model library**, load a checkpoint or download a variant. See
   [models and memory settings](docs/models.md) for supported formats.
3. Ask a question in chat. For a first agent task, choose a workspace
   folder and ask for a summary of a file. Keep **Request approval** on
   for browser actions, desktop control and commands.

To use a hosted model, choose **Settings → Model source → External API**.
The provider receives the context and tool results included in each request.
Use **Unload** in the model library to release local model memory.

## Try a small agent task

Open a copy of the [calculator demo](examples/agent-demo/README.md) as the
agent workspace. Ask the agent to run the four tests, fix `mean` in
`calculator.py` and run the tests again. Review the patch and check that
empty input raises `ValueError`. The demo README includes the CLI command.

## Prepare weights and add a draft

Under **Model library → Installed models**, select **Prepare** for a supported
Safetensors checkpoint. Choose a library folder with room for a second copy
and temporary files. Qwen requires a matching GGUF reference. DeepSeek V4
requires Mana Engine's DeepSeek converter environment (`MANA_ENGINE_CONVERTER_PYTHON`).
The library reports progress per stage and refreshes when the job finishes.

Drafts are optional downloads on **Model library → Installed**. Select the
matching draft, install any missing dependencies, then enable it in **Model
settings** and reload on a single GPU. Compatible variants share one draft.

| Draft | Compatible target |
| --- | --- |
| MTP | DeepSeek V4 Flash GGUF or prepared MXFP4, GLM 5.3 Flash GGUF, Qwen3.8 / Qwen4 and MiMo Flash RL GGUF |
| DSpark | DeepSeek V4.1 Flash 1214 and 1017 GGUF, each with its own Q8_0 draft |
| EAGLE3 | GPT-OSS 120B MXFP4 Safetensors |
| DFlash | MiniMax M2.7 compatible GGUF (UD-Q4_K_M, not IQ2_M). Input and output share 2,048 tokens. Prefix reuse is disabled. |

For **DeepSeek V4.1 Flash 1214**, choose a GGUF variant in **Model library → Download models**. No Prepare step is needed. For speculative decoding, select **Download DSpark** next to the installed 1214 model. Mana checks the draft against the target before enabling **Enable DSpark** in model settings. The 1017 draft cannot be used with 1214.

EAGLE3 and DFlash use Mana Engine's CUDA PyTorch runtime. Mana checks the draft
files and target before loading. To reuse downloaded files, put the MTP
GGUF or the matching EAGLE3 / DFlash `config.json` and `model.safetensors`
in `.drafts/<checkpoint>/<draft kind>/` under a library folder and refresh.

## Install with Python

The Python distribution is `mana-workspace`. Use `mana` for the command line
and `import mana` in Python. Version 0.1.0 depends on `mana-engine==0.1.0`.
Put both wheels in one directory and activate a fresh virtual environment.

```sh
python -m pip install ./mana_engine-0.1.0-py3-none-any.whl "./mana_workspace-0.1.0-py3-none-any.whl[platform,agent]"
mana platform
```

For a source install, see [installation and packaging](docs/build.md).
Use `mana setup --model qwen4` to build the local Qwen4 worker, followed
by `mana doctor --model qwen4`. Some original-weight paths require an additional Python environment.

| Goal | Entry point |
|---|---|
| Chat, knowledge bases, model API and workflows | [Workspace](docs/workspace.md) · `mana platform --help` |
| Run a task with tools | [Agent guide](docs/agent.md) · `mana agent run --help` |
| Check an evaluation plan | [Evaluation](docs/evaluation.md) · `mana eval plan --help` |
| Develop or package Mana | [Project layout](docs/project-structure.md) · [Contributing](CONTRIBUTING.md) |

Set `MANA_RUNTIME_ROOT` to choose the writable workspace directory and
`MANA_MODEL_ROOTS` for model search paths. Mana Engine uses `MANA_ENGINE_RUNTIME_ROOT`
for native artifacts. See [Apache-2.0](LICENSE) · [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md).
