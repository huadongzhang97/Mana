# Mana Workspace

<img src="docs/brand/mana.png" width="88" height="88" alt="Mana">

[English](README.md) · 简体中文

Mana 是面向 Windows 和 Linux 的个人 AI 工作台。你可以和模型对话，让 Agent 在指定目录里处理文件、检索知识库或执行工作流。[Mana Engine](docs/engine.md) 负责本地推理，按可用显存和内存从 SSD 加载模型权重。

![Mana 模型库和下载选项](docs/brand/library-zh-CN.png)

## 快速开始

在 `mana-workspace/` 目录中运行安装脚本。需要 64 位 Python 3.9+、pip 和 venv。脚本会创建独立虚拟环境，安装 Mana、Mana Engine 和 Agent 依赖，然后启动本地工作台。

| 平台 | 安装并启动 | 以后启动 |
| --- | --- | --- |
| Windows PowerShell | `.\install.ps1` | `.\.venv-mana\Scripts\mana.exe platform` |
| Linux | `bash install.sh` | `.venv-mana/bin/mana platform` |

安装脚本默认使用同一仓库中的 `../mana-engine` 源码。单独安装时可用 `--engine 路径` 指定可信的引擎源码目录或 wheel。仅安装可加 `--no-start`。在 WSL 的 `/mnt/` 下安装时，默认环境位于 `~/.local/share/mana/.venv-mana`。

打开终端显示的本机地址。本地推理需要 NVIDIA 驱动、CUDA Toolkit 和 C++ 工具链。在模型库按需安装后端，或在安装时加 `--model qwen4` 提前构建。Mana Engine 会检测 GPU 和 CPU，复用兼容的构建。语言模型权重需另行准备，详见[安装与构建](docs/build.md)。

1. 在「设置 → 模型设置 → 模型文件夹」添加本地模型目录。
2. 在模型库加载已有权重或下载指定版本。[模型与内存设置](docs/models.md)列出了可用格式。
3. 先发一条聊天消息，再选择工作目录，请 Agent 总结其中一个文件。使用浏览器、桌面和命令工具时建议先保持逐次审批。

若使用托管模型，在「设置 → 模型来源 → 外部 API」配置接口。服务提供方会收到请求中包含的上下文和工具结果。需要释放本地模型占用时，在模型库选择卸载。

## 试用 Agent

复制[计算器示例](examples/agent-demo/README.md)并将副本设为 Agent 工作目录。让它先运行四个测试，只修改 `calculator.py` 中的 `mean` 函数，再运行测试。检查修改内容，确认空输入触发 `ValueError`。示例里也有可直接使用的命令行版本。

## 预处理与辅助模型

打开 **模型库 → 已安装模型**，在支持的 Safetensors 版本旁点击 **Prepare · 预处理**。
选择有足够空间的模型库目录，保留原始权重并另存一份副本。Qwen 需要选择同款 GGUF
参考权重。DeepSeek V4 需要 Mana Engine 的转换环境，可通过 `MANA_ENGINE_CONVERTER_PYTHON` 指定。
模型库按阶段显示进度，完成后自动刷新。

在 **模型库 → 已安装模型** 按需下载辅助模型，兼容版本共用一份。
如有缺少的依赖，点击 **安装依赖**。校验通过后，在 **模型设置** 中开启相应选项并用单卡重新加载。

| 辅助模型 | 匹配的主模型 |
| --- | --- |
| MTP | DeepSeek V4 Flash GGUF 或已预处理的 MXFP4、GLM 5.3 Flash GGUF、Qwen3.8 / Qwen4 和 MiMo Flash RL GGUF |
| DSpark | DeepSeek V4.1 Flash 1214 和 1017 GGUF，分别使用各自的 Q8_0 辅助权重 |
| EAGLE3 | GPT-OSS 120B MXFP4 Safetensors |
| DFlash | MiniMax M2.7 兼容 GGUF（支持 UD-Q4_K_M，不支持 IQ2_M）。输入和输出合计最多 2,048 个 token，关闭前缀复用。 |

使用 **DeepSeek V4.1 Flash 1214** 时，在 **模型库 → 下载模型** 选择 GGUF 量化版本即可，无需预处理。需要投机解码时，在已安装的 1214 模型旁选择 **下载 DSpark**。匹配检查通过后，才能在模型设置中打开 **启用 DSpark**。1017 的辅助权重不能与 1214 混用。

EAGLE3 和 DFlash 使用 Mana Engine 的 CUDA PyTorch 运行环境。如已有文件，可将 MTP 的 GGUF
或对应版本的 EAGLE3 / DFlash 的 `config.json` 和 `model.safetensors`
放到模型库的 `.drafts/<模型名>/<辅助类型>/` 后刷新。

## 用 Python 安装

Python 发行包名为 `mana-workspace`，命令行使用 `mana`，Python 中使用 `import mana`。0.1.0 版依赖 `mana-engine==0.1.0`。将两个 wheel 放在同一目录，激活新的虚拟环境后运行以下命令。

```sh
python -m pip install ./mana_engine-0.1.0-py3-none-any.whl "./mana_workspace-0.1.0-py3-none-any.whl[platform,agent]"
mana platform
```

从源码安装请看[安装与打包](docs/build.md)。例如，运行 `mana setup --model qwen4` 准备本地 Qwen4 执行器，用 `mana doctor --model qwen4` 检查。部分原始权重路径另需 Python 环境。

| 任务 | 入口 |
|---|---|
| 对话、知识库、模型 API 和工作流 | [工作台](docs/workspace.md) · `mana platform --help` |
| 用工具执行任务 | [Agent 指南](docs/agent.md) · `mana agent run --help` |
| 检查评测方案 | [评测指南](docs/evaluation.md) · `mana eval plan --help` |
| 开发和构建 | [项目结构](docs/project-structure.md) · [贡献指南](CONTRIBUTING.md) |

`MANA_RUNTIME_ROOT` 指定工作台数据目录，`MANA_MODEL_ROOTS` 指定模型搜索目录。Mana Engine 用 `MANA_ENGINE_RUNTIME_ROOT` 定位原生组件。另见[Apache-2.0 许可证](LICENSE) · [署名说明](NOTICE)和[第三方说明](THIRD_PARTY_NOTICES.md)。
