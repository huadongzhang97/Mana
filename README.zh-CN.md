# Mana

[English](README.md) · 简体中文

<img src="mana-workspace/docs/brand/mana.png" width="88" height="88" alt="Mana">

**在 Windows 和 Linux 个人电脑上运行本地大模型与个人智能体。**

Mana 利用 SSD、系统内存和显存协同运行混合专家模型。你可以打开工作台聊天、调用工具或运行工作流，也可以在自己的应用中单独集成推理引擎。

![Mana 模型库](mana-workspace/docs/brand/library.png)

| 组件 | 源码安装 | Python 导入 | 命令 |
| --- | --- | --- | --- |
| [Mana Workspace 工作台](mana-workspace/README.zh-CN.md) | `python install.py` | `mana` | `mana platform` |
| [Mana Engine 推理引擎](mana-engine/README.zh-CN.md) | `python install.py engine --no-build` | `mana_engine` | `mana-engine --help` |

## 快速开始

在仓库根目录执行下列命令。请准备 64 位 Python 3.9 或更高版本、pip 和 venv。
工作台自动安装仓库中配套的引擎。只安装引擎时，无需安装工作台。模型权重需另行准备。

| 目标 | Windows PowerShell | Linux |
| --- | --- | --- |
| 安装并打开工作台 | `.\install.ps1` | `bash install.sh` |
| 再次启动 | `.\.venv-mana\Scripts\mana.exe platform` | `.venv-mana/bin/mana platform` |
| 只构建 Qwen4 引擎 | `.\install.ps1 engine --model qwen4` | `bash install.sh engine --model qwen4` |
| 检查引擎 | `.\.venv-mana-engine\Scripts\mana-engine.exe doctor --model qwen4` | `.venv-mana-engine/bin/mana-engine doctor --model qwen4` |

两种安装命令均可加 `--dry-run` 预览安装计划。只安装工作台而不启动时加 `--no-start`。
如果在 WSL 的 `/mnt/` 下安装，请使用脚本打印的环境路径。每个子目录都提供独立的安装脚本、构建配置、测试和中英文文档。

本地推理需配备兼容的硬件、CUDA 和 C++ 构建工具。详见[硬件和构建](mana-engine/docs/build.md)、[模型支持](mana-engine/docs/models.md)与[工作台安装](mana-workspace/docs/build.md)。

[贡献指南](CONTRIBUTING.md) · [Apache-2.0 许可证](LICENSE) · [署名说明](NOTICE)
