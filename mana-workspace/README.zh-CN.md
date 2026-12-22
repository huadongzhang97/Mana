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

## 外部模型

在 Windows 或 Linux 的个人工作台打开**设置 → 模型来源 → 外部 API**。

1. 选择 OpenAI、Anthropic、Google Gemini、DeepSeek、OpenRouter、通义千问（国际或中国内地）、Ollama 或 LM Studio。手填地址时，自动识别会匹配 Anthropic 和 Gemini 的官方 API 主机，其他地址默认使用 Chat Completions。使用代理时可以手选协议。
2. 按需填入密钥，点击**获取模型**查询服务商的模型列表，也可以手填模型 ID。检查上下文预算、工具和图片能力提示，按服务实际支持情况勾选推理档位。能力未知时可以手动设置。档位全部留空时沿用模型默认设置。
3. **测试连接**会发送一条不调用工具的简短提示，可能产生费用。点击**使用外部 API**保存并选中模型。用**新增连接**添加其他模型，之后在输入框底部切换模型和推理档位。换模型时，推理强度恢复为模型默认值。自定义地址未提供档位信息时，可展开**手动配置推理档位**。只接受普通 JSON 响应的服务可关闭流式显示。

相同地址和协议的模型共用密钥。更新密钥会同步影响这些模型，删除最后一个对应连接才会移除密钥。Windows 使用当前用户的 DPAPI，Linux 将凭据文件权限设为 `0600`。可信局域网以外请使用 HTTPS。

聊天、知识库问答和 Agent 任务会将请求所需的对话、检索片段和工具结果发送给所选服务。工作台工具需要使用内置服务并手动授权，获批的图片输入还需单独启用。定时工作流独立使用创建时绑定的 API 连接，聊天切换模型不会改变它。删除该连接会导致相应任务失效。本地定时任务使用执行时已加载的本地模型。切换到外部服务后，本地权重仍然驻留，可在模型库选择卸载。

在同一聊天切换到其他 API 连接后，可选择**共享历史**或**新聊天**。历史含已有附件文本，新聊天仍可使用已开启的记忆和应用知识库。**输出上限**按模型保存在当前浏览器中，达到上限后可点击**继续生成**发起新请求。发送前会估算包含检索内容和工具定义的上下文用量，实际分词以服务商为准。

## 工作台初始化

在运行 Mana 的电脑上，打开**设置 → 工作台初始化**。首次使用还可以在欢迎页点击**检测本机配置并选择模型**。检查内存、显存、CPU 指令集、CUDA 与编译器后，点击**打开模型库**查看建议的权重版本，确认后再下载。实际内存需求还取决于上下文长度和其他程序占用。也可以选择**外部 API**。

| 可选工具 | 安装方式 |
| --- | --- |
| 知识库 | 点击**知识库向量模型 → 安装**，启用本地多语言检索。也可在知识库页面直接进入。 |
| 浏览器 | Windows 优先使用已安装的 Edge。其他情况可点击安装 Playwright Chromium。精简版 Linux 若缺少系统库，在工作台环境运行 `python -m playwright install-deps chromium`，此步骤可能需要管理员权限。 |
| OCR 与视觉理解 | OCR 会创建独立的 CPU 工具环境，需数 GB 空间。视觉理解复用该环境并下载 SmolVLM。安装后重启工作台，默认个人配置会自动启用。 |

源码脚本和安装后的命令默认共用资源目录。Windows 为 `%LOCALAPPDATA%\Mana`，Linux 为 `~/.local/share/Mana`，WSL 为 `~/mana-linux`。如需复用已有资源，在运行脚本和启动工作台前将 `MANA_RUNTIME_ROOT` 设为包含 `.agent-models` 的目录的绝对路径。安装日志位于该目录下的 `setup/install.log`。自定义 Agent 配置保留原有权限。

在**模型库 → 模型库任务**中，可以暂停或取消主模型与辅助模型下载，操作在下一个传输检查点生效。取消后保留分片，再次下载同一版本时可复用。重启工作台后，未完成任务以暂停状态恢复，点击**继续**即可逐个恢复。中断的 Prepare 任务会重新进入预处理流程。

## 试用 Agent

复制[计算器示例](examples/agent-demo/README.md)并将副本设为 Agent 工作目录。让它先运行四个测试，只修改 `calculator.py` 中的 `mean` 函数，再运行测试。检查修改内容，确认空输入触发 `ValueError`。示例里也有可直接使用的命令行版本。

## 存储管理

打开 **模型库 → 存储管理**，查看原始权重、预处理副本、辅助模型、未完成下载和可清理的构建中间文件。**校验 SHA256** 使用下载时保存的校验值，手动导入且没有校验记录的文件无法比对。**清理**前会列出目录和文件，请先卸载模型并完成或取消待处理任务。移除预处理副本后可重新 Prepare，移除托管的辅助模型后可从主模型重新下载。外部文件和共享驱动缓存由用户自行管理。

临时分片校验失败时自动重新下载一次。任务失败后点击**重试**，已验证的分片会复用。每个模型版本建议独占一个目录，分片归属不明确时会阻止整组删除。

## 社区模型

在 Windows 或 Linux 的个人模式打开**模型库 → 导入社区模型**。

- **添加本地目录**直接登记已有模型或模型库，无需复制。每种 GGUF 量化和它的全部分片放在同一目录。Safetensors 需要 `config.json`、`model.safetensors.index.json`、所有索引分片和后端所需的分词器文件。
- 输入公开 Hugging Face 仓库的 `owner/model`，点击**查找权重**，确认版本、文件、体积和目标目录后加入队列。续传会沿用同一版本。Mana 只下载权重和选定的元数据，跳过仓库脚本，检查权重 SHA256 和文件头后才移入模型库。
- **兼容架构**表示通过本地文件头检查。**内置来源下载**还具有匹配内置仓库的下载记录。两者都不代表输出质量认证。若显示暂不支持或文件不完整，请检查分片、编码和[架构列表](../mana-engine/README.zh-CN.md#识别模型)。单独的 LoRA 适配器需要先合并。

改名或微调的模型可沿用原后端。预处理及辅助模型仍单独检查。识别主模型不会自动启用 MTP、DSpark、DFlash 或 EAGLE3。DSpark 需要匹配 V4.1 的具体版本，修改词表也可能导致辅助模型不兼容。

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
python -m pip install ./mana_engine-0.1.0-py3-none-any.whl ./mana_workspace-0.1.0-py3-none-any.whl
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
