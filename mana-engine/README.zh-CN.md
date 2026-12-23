# Mana Engine

[English](README.md) · 简体中文

**即使显存装不下全部专家权重，也能在自己的电脑上运行混合专家（MoE）大模型。**

Mana Engine 把模型权重放在本地 SSD 上，借助内存和显存缓存专家。模型为每个 token 选出要用的专家后，Mana Engine 直接复用已缓存的权重，按需读取缺失的部分。你可以在 Windows 和 Linux 上通过命令行运行模型，在 Python 中集成推理，或启动本地 HTTP 服务。

Mana Engine 可以独立使用。如果你还需要模型库、聊天界面、智能体工具和工作流，可以使用 **Mana Workspace**。它以 Mana Engine 作为本地推理引擎。

## 从 PyPI 安装

在 64 位 Python 3.9+ 的虚拟环境中安装 [Mana Engine](https://pypi.org/project/mana-engine/)：

```sh
python -m pip install mana-engine
mana-engine --help
```

如果已安装 `mana-workspace`，可直接配置模型后端。

## 第一次运行

下面以 **Qwen4-35B-A3B GGUF** 为例。请另行下载权重，将同一量化版本的所有分片放在一个目录中。

| 要求 | 所需环境 |
| --- | --- |
| CPU 与存储 | 支持 AVX2 和 FMA 的 x86-64 处理器，本地 SSD 用于存放权重 |
| GPU | NVIDIA 显卡、驱动和兼容的 CUDA Toolkit |
| Python | 64 位 Python 3.9+，包含 pip 和 venv |
| C++ 工具链 | Windows 安装 Visual Studio 2022 的“使用 C++ 的桌面开发”和 Windows SDK。Linux 安装与 CUDA 兼容的 GCC/G++。 |

在同一虚拟环境中构建并检查 Qwen4 后端。构建时会复用已有的 CMake 和 Ninja，缺少的工具会自动下载到 Mana 专用的构建环境。如需只检查环境而不安装任何工具，运行 `mana-engine setup --model qwen4 --check`。

```sh
mana-engine setup --model qwen4
mana-engine doctor --model qwen4
```

将下面的示例路径替换为你的 GGUF 目录。

**Windows · PowerShell**

```powershell
$model = "D:\models\Qwen4-35B-A3B-GGUF\UD-Q4_K_XL"
mana-engine run qwen --model $model --prompt "天空为什么是蓝色的？" --tokens 64
```

**Linux · Bash**

```bash
model="$HOME/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL"
mana-engine run qwen --model "$model" --prompt "天空为什么是蓝色的？" --tokens 64
```

**调整内存和显存占用。** 建议先使用自动分配。如需手动设置 Qwen 的专家缓存上限，可在 `mana-engine run qwen` 后加上 `--ram-cache-gib` 和 `--gpu-cache-gib`。请为上下文、其他权重和临时缓冲区留出空间。

## 从源码安装

如果你已克隆仓库，可在 `mana-engine/` 目录中用下列脚本代替上面的 pip 安装和后端构建。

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

如果在 WSL 的 `/mnt/` 下使用源码，请改用 `source ~/.local/share/mana-engine/.venv-mana-engine/bin/activate` 激活环境。如果 PowerShell 禁止执行脚本，运行 `python -I install.py --model qwen4`，再用 `.\.venv-mana-engine\Scripts\mana-engine.exe` 代替 `mana-engine`。

**构建选项。** 安装器会创建虚拟环境并构建所选后端。省略 `--model qwen4` 会构建本机适用的全部后端，首次可能下载数 GB 依赖。用 `--dry-run` 预览安装计划，`--no-build` 暂缓原生构建，`--venv 路径` 指定虚拟环境。详见[构建指南](docs/build.md)。

下载支持断点续传，临时分片校验失败时会重新下载该分片一次。已有正式权重校验失败时不会自动覆盖。

## Mana Engine 如何利用你的硬件

- **三级存储。** 你可以分别设置内存和显存中的专家缓存预算，也可以让 Mana Engine 自动分配。Mana Engine 会并发读取互不依赖的数据。若多个请求同时需要同一份权重，只需读取一次。
- **长提示词处理。** 在支持分组执行的后端上，Mana Engine 按层分组，让多个输入块复用同一组权重。处理提示词时，Mana Engine 从解码缓存中临时借用显存，存放权重和中间激活，开始生成前再归还。
- **CPU 与 GPU 协同计算。** 对于支持异构执行的模型，CPU 和 GPU 可以同时计算不同的专家。安装器会识别 GPU 架构，并根据 CPU 支持的指令集选择 AVX2、AVX-512 或 VNNI 优化。
- **投机解码。** 支持的模型可以加载配套的辅助权重。Mana Engine 按模型和后端提供 MTP、DSpark、EAGLE3 和 DFlash 支持。

## 选择模型

为 `mana-engine setup` 和 `mana-engine doctor` 传入相同的选项。例如，先运行 `mana-engine setup --model glm --format gguf`，再运行 `mana-engine doctor --model glm --format gguf`。其他权重格式的用法见[模型指南](docs/models.md)。

| 模型系列 | GGUF 构建选项 | 其他权重格式 |
| --- | --- | --- |
| [Qwen4 / Qwen3.8](docs/qwen.md) | `--model qwen4` 或 `--model qwen38` | 预处理后的 BF16 / FP8 |
| [DeepSeek V4](docs/deepseek.md) | `--model deepseek --format gguf` | MXFP4 导入或 Torch 参考实现 |
| [DeepSeek V4.1 Flash 1214 / 1017](docs/deepseek41.md) | `--model deepseek41` | — |
| [GPT-OSS](docs/gpt-oss.md) | `--model gpt-oss --format gguf` | MXFP4 |
| [MiniMax](docs/minimax.md) | `--model minimax --format gguf` | FP8 |
| [MiMo / GLM](docs/hf-models.md) | `--model mimo --format gguf` 或 `--model glm --format gguf` | Safetensors |

### 什么时候需要预处理

**GGUF 可以直接加载。** 使用 Qwen4-35B-A3B 或 Qwen3.8-Flash-Next 的 BF16 / FP8 Safetensors 权重时，需要先转换一次。选择同一模型检查点的 GGUF 作为参考，提供权重布局和分词器信息。如果通过 pip 单独安装了引擎，请运行 `python -m pip install "mana-engine[prepare]"` 补齐转换依赖。

```sh
mana-engine prepare auto --model /models/Qwen4-35B-A3B-FP8 --dry-run
mana-engine prepare auto --model /models/Qwen4-35B-A3B-FP8 --reference /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL
```

请同时保留原始分片和转换副本。使用相同的运行时根目录时，Mana Engine 会复用有效的转换结果。默认输出到模型目录旁的 `.mana-engine-prepared`，也可以用 `--output` 指向其他磁盘上的空目录。

[DeepSeek V4 MXFP4](docs/deepseek.md) 需要在独立环境中安装 `deepseek-prepare` 扩展，用 `--python` 指定该环境的解释器，无需传入 `--reference`。

### 可选的辅助模型

**DeepSeek V4.1 Flash 1214** 使用同版本的 DSpark Q8_0。将模型库目录加入 `MANA_ENGINE_MODEL_ROOTS` 后，运行 `mana-engine run deepseek41 --revision 1214 --quant UD-IQ2_XXS --dspark`。只运行主模型时省略 `--dspark`。详见[权重选择与 DSpark 下载](docs/deepseek41.md)。

在单 GPU 的 Python 会话配置中，设置 `draft_path` 并启用 `settings.speculative=true`。MTP 和 DSpark 使用匹配的 GGUF 文件。GPT-OSS 120B Safetensors 使用 lmsys EAGLE3 目录，MiniMax M2.7 UD-Q4_K_M GGUF 使用 NVIDIA DFlash 目录。两个目录都需要包含 `config.json` 和 `model.safetensors`。DFlash 的输入和输出合计最多 2,048 个 token，且不启用前缀复用。

## 识别模型

Windows 和 Linux 都可运行 `mana-engine detect "模型目录"`。该命令在 CPU 上读取文件头和分片索引，给出模型家族、格式、架构、上下文上限、路由专家数、原生执行配置及所需的预处理。下方 Python 示例中的 `family` 和 `format` 均可设为 `"auto"`，`path` 指向单一版本目录。

| 模型 | GGUF 架构 | 带索引的 Safetensors model_type |
| --- | --- | --- |
| Qwen3.8 / Qwen4 | `qwen4exp`（路由 10 / 8 个专家） | `qwen4_exp`、`qwen4_moe` |
| DeepSeek V4 | `deepseek4` | `deepseek_v4` |
| DeepSeek V4.1 | `deepseek41` | — |
| GPT-OSS | `gpt-oss` | `gpt_oss` |
| MiniMax | `minimax-m2` | `minimax_m2` |
| MiMo | `mimo2` | `mimo_v2` |
| GLM | `glm5-next` | `glm5_next` |

识别阶段检查权重结构，加载时由执行器检查具体张量类型、分词器和计算图。微调版和已合并的 LoRA 需要完整权重及受支持的布局。文件名或量化标签相同不能保证兼容。Qwen Safetensors 预处理时应选用分词器一致且结构匹配的 GGUF 参考模型。

## 在应用中使用 Mana Engine

**Python** · 将处理函数传给 `with_engine`，即可在函数内让多次请求复用已加载的模型。函数退出时，Mana Engine 会释放会话。

```python
from mana_engine import with_engine

spec = {
    "family": "qwen",
    "format": "gguf",
    "path": "/models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL",
    "settings": {"context": 4096, "cpu_threads": 8},
}

def reply(session):
    messages = [{"role": "user", "content": "什么是缓存？"}]
    return session.generate(messages, 64, lambda text: print(text, end="", flush=True))

result = with_engine(spec, reply)
```

**HTTP** · 启动本地 Qwen 服务，将客户端的 API 地址设为 `http://127.0.0.1:8000/v1`。

```sh
mana-engine serve qwen --model /models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL --host 127.0.0.1 --port 8000
```

通过 `GET /v1/models` 查询模型 ID，通过 `POST /v1/chat/completions` 发送消息。

## 更多文档

- [构建与排错](docs/build.md) · [模型指南](docs/models.md) · [运行参数](docs/native-configuration.md)
- [Python SDK 与架构](docs/design.md) · [专家权重加载](docs/expert-supply.md) · [长提示词显存复用](docs/prefill-supply.md)
- [贡献指南](CONTRIBUTING.md) · [Apache-2.0 许可证](LICENSE) · [署名说明](NOTICE) · [第三方组件](THIRD_PARTY_NOTICES.md)
