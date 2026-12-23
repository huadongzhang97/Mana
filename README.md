# Mana

English · [简体中文](README.zh-CN.md)

<img src="mana-workspace/docs/brand/mana.png" width="88" height="88" alt="Mana">

**Run local models and personal AI agents on Windows and Linux.**

Mana uses SSD storage, system RAM and GPU memory together to run large
mixture-of-experts models on a personal computer. Use the workspace for chat,
tools and workflows, or embed the inference engine in your own application.

## Get started

Install and start [Mana Workspace](https://pypi.org/project/mana-workspace/) in a virtual environment with 64-bit Python 3.9 or newer.

```sh
python -m pip install mana-workspace
mana platform
```

Open the local URL printed in the terminal. The workspace installs the matching
Mana Engine automatically. You can connect an external API right away or use the
model library to download weights and set up local inference.

**Only need the inference engine?** Install [Mana Engine](https://pypi.org/project/mana-engine/) on its own.

```sh
python -m pip install mana-engine
mana-engine --help
```

[Workspace guide](mana-workspace/README.md) · [Engine guide](mana-engine/README.md)

![Mana model library](mana-workspace/docs/brand/library.png)

## First run

Open **Check this PC and choose a model** on the welcome screen, or go to
**Settings → Workspace setup**. Check your GPU, RAM, CUDA and compiler, then
open a suggested model in the library or connect an external API. The
suggestion does not start a download.

Install local search, browser support, OCR and vision as needed. The
[workspace guide](mana-workspace/README.md#workspace-setup) covers storage,
download recovery and Linux prerequisites.

To use a hosted or LAN model, open **Settings → Model source → External API**.
Select a provider, fetch its models or enter an ID, then save the connection.
Switch models and reasoning levels in the composer. The optional connection
test sends a short prompt and may incur charges. See
[external model setup](mana-workspace/README.md#external-models).

Use **Model library → Storage** to verify downloads and clean up managed copies. Chat asks before sharing history with a different API connection. Scheduled workflows retain their selected API connection independently.

Local inference requires compatible hardware, CUDA and C++ build tools.
Mana installs missing CMake and Ninja tools when you build a backend that needs them.
See [hardware and builds](mana-engine/docs/build.md), [models](mana-engine/docs/models.md)
and [workspace setup](mana-workspace/docs/build.md).

## Community checkpoints

In **Model library → Import a community model**, add a local folder or enter a public Hugging Face `owner/model`. Mana identifies the backend from GGUF metadata or an indexed Safetensors checkpoint. A fine-tune or merged LoRA can use the same path as its base model when the architecture, tensor layout and encoding match. Use one folder per variant. See [import and Prepare](mana-workspace/README.md#community-models) and [engine detection](mana-engine/README.md#identify-a-checkpoint).

## Install from source

If you cloned the repository, run the scripts below from its root. They create a virtual environment using 64-bit Python 3.9+ with pip and venv.

| Goal | Windows PowerShell | Linux |
| --- | --- | --- |
| Install and open the workspace | `.\install.ps1` | `bash install.sh` |
| Open it again | `.\.venv-mana\Scripts\mana.exe platform` | `.venv-mana/bin/mana platform` |
| Build the engine alone for Qwen4 | `.\install.ps1 engine --model qwen4` | `bash install.sh engine --model qwen4` |
| Check the engine | `.\.venv-mana-engine\Scripts\mana-engine.exe doctor --model qwen4` | `.venv-mana-engine/bin/mana-engine doctor --model qwen4` |

Use `--dry-run` to preview either installation or `--no-start` to install the
workspace without opening it. On WSL with a checkout under `/mnt/`, use the
environment path printed by the installer. Each directory also has its own
installer, build metadata, tests and bilingual guide.

[Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE)

<a href="https://www.realworldlabs.com/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="mana-workspace/docs/brand/realworld-labs-white.svg">
    <img src="mana-workspace/docs/brand/realworld-labs.png" width="192" alt="Realworld Labs">
  </picture>
</a>
