# Mana

[English](README.md) · 简体中文

<img src="mana-workspace/docs/brand/mana.png" width="88" height="88" alt="Mana">

**在 Windows 和 Linux 个人电脑上运行本地大模型与个人智能体。**

Mana 利用 SSD、系统内存和显存协同运行混合专家模型。你可以打开工作台聊天、调用工具或运行工作流，也可以在自己的应用中单独集成推理引擎。

## 快速开始

在 64 位 Python 3.9+ 的虚拟环境中运行以下命令，安装并启动 [Mana Workspace](https://pypi.org/project/mana-workspace/)：

```sh
python -m pip install mana-workspace
mana platform
```

打开终端显示的本机地址即可使用。工作台会自动安装匹配的 Mana Engine，无需克隆仓库。你可以直接接入外部 API，或在模型库中下载权重并配置本地推理。

**只需要推理引擎？** [Mana Engine](https://pypi.org/project/mana-engine/) 可以独立安装：

```sh
python -m pip install mana-engine
mana-engine --help
```

[工作台指南](mana-workspace/README.zh-CN.md) · [引擎指南](mana-engine/README.zh-CN.md)

![Mana 模型库](mana-workspace/docs/brand/library-zh-CN.png)

## 首次使用

在欢迎页点击**检测本机配置并选择模型**，也可以从**设置 → 工作台初始化**进入。
查看显卡、内存、CUDA 和编译器的检测结果，再前往模型库查看推荐的权重，或接入外部 API。推荐操作不会自动下载模型。

知识库向量模型、浏览器、OCR 和视觉理解工具均可按需安装。
[工作台指南](mana-workspace/README.zh-CN.md#工作台初始化)介绍了资源目录、下载恢复流程和 Linux 依赖。

使用云端或局域网模型时，打开**设置 → 模型来源 → 外部 API**，选择服务商，获取模型列表或手填 ID。保存后可在输入框附近切换模型和推理档位。可选的连接测试会发送一条简短提示，可能产生费用。详见[外部模型设置](mana-workspace/README.zh-CN.md#外部模型)。

在**模型库 → 存储管理**中校验下载并清理托管副本。切换到其他 API 连接后，发送历史前会先确认。定时工作流独立保留绑定的 API 连接。

本地推理需配备兼容的硬件、CUDA 和 C++ 构建工具。构建后端时，Mana 会按需自动安装缺少的 CMake 和 Ninja。详见[硬件和构建](mana-engine/docs/build.md)、[模型支持](mana-engine/docs/models.md)与[工作台安装](mana-workspace/docs/build.md)。

## 社区模型

在**模型库 → 导入社区模型**中添加本地目录，或输入公开 Hugging Face 仓库的 `owner/model`。Mana 根据 GGUF 元数据或带索引的 Safetensors 权重选择后端。微调版、已合并 LoRA 的完整权重只要架构、张量布局和编码兼容，就可以沿用原模型路径。每种量化请单独放一个目录。详见[导入与预处理](mana-workspace/README.zh-CN.md#社区模型)和[引擎识别](mana-engine/README.zh-CN.md#识别模型)。

## 从源码安装

如果你已克隆仓库，可在仓库根目录使用以下脚本。脚本会创建虚拟环境，请准备 64 位 Python 3.9+、pip 和 venv。

| 目标 | Windows PowerShell | Linux |
| --- | --- | --- |
| 安装并打开工作台 | `.\install.ps1` | `bash install.sh` |
| 再次启动 | `.\.venv-mana\Scripts\mana.exe platform` | `.venv-mana/bin/mana platform` |
| 只构建 Qwen4 引擎 | `.\install.ps1 engine --model qwen4` | `bash install.sh engine --model qwen4` |
| 检查引擎 | `.\.venv-mana-engine\Scripts\mana-engine.exe doctor --model qwen4` | `.venv-mana-engine/bin/mana-engine doctor --model qwen4` |

两种安装命令均可加 `--dry-run` 预览安装计划。只安装工作台而不启动时加 `--no-start`。
如果在 WSL 的 `/mnt/` 下安装，请使用脚本打印的环境路径。每个子目录都提供独立的安装脚本、构建配置、测试和中英文文档。

[贡献指南](CONTRIBUTING.md) · [Apache-2.0 许可证](LICENSE) · [署名说明](NOTICE)

<a href="https://www.realworldlabs.com/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="mana-workspace/docs/brand/realworld-labs-white.svg">
    <img src="mana-workspace/docs/brand/realworld-labs.png" width="192" alt="Realworld Labs">
  </picture>
</a>
