# Mana

English · [简体中文](README.zh-CN.md)

<img src="mana-workspace/docs/brand/mana.png" width="88" height="88" alt="Mana">

**Run local models and personal AI agents on Windows and Linux.**

Mana uses SSD storage, system RAM and GPU memory together to run large
mixture-of-experts models on a personal computer. Use the workspace for chat,
tools and workflows, or embed the inference engine in your own application.

![Mana model library](mana-workspace/docs/brand/library.png)

| Component | Install from source | Python import | Command |
| --- | --- | --- | --- |
| [Mana Workspace](mana-workspace/README.md) | `python install.py` | `mana` | `mana platform` |
| [Mana Engine](mana-engine/README.md) | `python install.py engine --no-build` | `mana_engine` | `mana-engine --help` |

## Get started

From the repository root, use 64-bit Python 3.9 or newer with pip and venv.
The workspace installer includes the matching local engine. The engine
installer works independently. Neither installer downloads model weights.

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

Local inference requires compatible hardware, CUDA and C++ build tools.
See [hardware and builds](mana-engine/docs/build.md), [models](mana-engine/docs/models.md)
and [workspace setup](mana-workspace/docs/build.md).

[Contributing](CONTRIBUTING.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE)
