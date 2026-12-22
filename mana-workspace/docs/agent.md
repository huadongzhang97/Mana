# Mana Agent

产品侧的本地任务执行器。它通过 Mana Engine 调用模型，完成“模型生成 → 校验工具调用 → 执行工具 → 回填结果 → 继续生成”，支持网页会话与独立命令行任务。工具编排只发生在模型调用之间，不把原生解码改回逐层 Python 执行。

## 一个命令打开工作台

~~~powershell
python -m mana platform --workspace "./examples/agent-demo"
~~~

打开终端显示的工作台地址，选择模型并直接在聊天框描述任务。工具进度、审批和追问会显示在对话中。省略 `--workspace` 时，个人工作台使用其数据目录下的 `workspace` 文件夹。

成功任务后模型继续驻留，续聊复用同一个模型。多个任务排队串行执行；同一模型执行 Agent 时阻止聊天和模型切换。取消任务后可在模型库中单独卸载模型。服务重启只将未完成任务标为中断，不自动执行历史命令。

默认配置 configs/agents/qwen-q2.json 提供 unit-tests 命令。可通过 --agent-profile 指定自己的命令和联网域名配置；网页使用当前加载模型，不受该 profile 的模型字段限制。部署单独的模型服务时，可用其 --no-agent 参数关闭任务服务。

启用本机桌面工具可传入 `--agent-profile configs/agents/desktop.json`，也可在现有 profile 的 `extensions` 中设置 `"desktop": true`。窗口查找、控件操作、截图和键鼠输入的用法见[桌面操控](workspace.md#控制本机桌面)。

## 子 Agent

例如直接发送：

> 用两个只读子 Agent，分别分析这个项目的代码结构和测试覆盖，等它们完成后汇总。

输入框中的「子 Agent」开关控制是否允许模型分工，设置可选择同时运行 1–4 个子任务。工具接口为 spawn_agent、list_agents、wait_agents、message_agent、cancel_agent。每轮最多创建 8 个子任务，深度为 1，子任务不能继续派生。

每个子 Agent 有独立的模型对话、工具实例和执行记录，共用同一个驻留模型及父任务总时限。**工具可以并行；模型推理通过公平队列串行共享，不重复加载模型，也不保证多 Agent 更快。** Agent 主任务和所有子任务合计输出预算为 32768 tokens，子任务最多 16 个模型轮次且不超过父任务限制。各模型路径复用同一编排层；本次实际模型验收使用 Qwen，其他模型的分工质量仍取决于其工具调用能力。

子任务默认只读；permission="inherit" 才继承父任务已授予的权限，不能将只读父任务升级为可写。子任务不提供临时命令或交互终端，可使用父任务预先登记并按权限审批的命令。共享工作目录的文件修改和命令串行提交，文件工具继续检查读取时的哈希。它们不是独立的操作系统沙箱。

主 Agent 必须等待并审阅结果；提前给出最终回复时，运行器会先收集未汇总的子任务，再要求它完成汇总。子任务附件会导入父会话，支持预览、下载及后续修改；通过文件工具产生的修改纳入同一轮撤销。历史子任务可以从原回复打开。

「停止」子任务不会卸载模型；若该子任务正在生成，会先排空当前原生推理响应，再停止后续操作，避免串扰下一次模型请求。输入框旁的停止按钮取消整个任务及子任务，并卸载当前模型。补充消息在下一轮模型调用前送达。服务重启将未完成子任务标记为中断，不重放副作用。

上下文压缩和恢复见[上下文管理](agent-context.md)。

## 权限和工具

| 模式 | 文件写入 | 登记命令 | 临时命令 |
|---|---|---|---|
| ask：逐项确认（网页默认） | 展示 diff 后批准 | 展示 argv 后批准 | 需显式开启，且每次批准 |
| workspace：工作目录自动执行（CLI 默认） | 自动 | 自动 | 需显式开启，且每次批准 |
| read-only：只读 | 禁止 | 禁止 | 禁止 |

最终复验由用户在设置中主动选择，模型结束后自动独立重跑；即使模型在答复中说“未运行命令”，也应以复验记录为准。不需要时选择“不额外运行”。

| 工具 | 行为 |
|---|---|
| list_files / read_file / search_files | 列目录、分页读取 UTF-8 原文（行号元数据独立返回）、字面搜索 |
| replace_text / create_file / delete_file | 先读后改、唯一匹配替换、新建不覆盖、备份后删除单个文件 |
| run_command | 运行用户 profile 中按名称登记的固定 argv |
| exec_command | 用户开启后允许模型提出 argv；仍逐次批准，不经 shell 拼接 |
| update_plan / remember | 保存短计划和会话笔记 |
| ask_user | 暂停任务等待补充信息 |
| fetch_url | 仅允许 profile 登记的公开 HTTPS 域名，无登录凭据 |
| read_document / search_documents | PDF、DOCX、PPTX、XLSX 和文本的文字提取与关键词检索，返回源文件及页／段／表位置 |
| mcp_list_tools / mcp_call | 按 operator allowlist 发现并调用 stdio 或远程 HTTP MCP 工具；参数按服务的 JSON Schema 校验 |
| browser_navigate / browser_snapshot / browser_screenshot | 在独立浏览器会话打开允许的站点、读取页面、保存截图 |
| browser_click / browser_fill / browser_press | 对最新页面中的元素操作，每次需要批准；只读模式不提供 |

文件工具限制在工作目录内，拒绝路径越界、链接、junction、硬链接和受保护目录；UTF-8 文件最多 1 MiB。修改保存前后内容、diff 和哈希，撤销拒绝覆盖后来的人为改动。撤销只覆盖文件工具记录的变更，不回滚命令产生的任意副作用。

命令可以执行项目代码，并拥有当前用户的系统权限；目录检查不是操作系统沙箱。请使用可信项目。命令输出返回有截断标记的 16 KiB 摘录。工具结果、文件内容和联网文字被作为数据处理，不作为授予权限的依据。

fetch_url 默认关闭。network_domains 按精确主机名匹配，不允许私网、回环、非 HTTPS 或转向未授权域名；输出有大小和超时限制。这是网页文本读取，不是搜索引擎或浏览器自动化。

## 命令行

~~~powershell
python -m mana agent run --workspace "./examples/agent-demo" --task "检查代码并修复问题，运行 unit-tests 验证" --verify unit-tests --permission ask
~~~

任务结束后释放模型；CLI 再次继续任务会重新加载，模型服务续聊保留模型。

~~~powershell
python -m mana agent resume --run ".\runs\agent\某次运行" --task "继续完成测试"
python -m mana agent inspect --run ".\runs\agent\某次运行"
python -m mana agent rollback --run ".\runs\agent\某次运行"
~~~

--plan 只预检，不加载模型；--task-file 支持文本任务；--output 必须为新目录。
--max-steps、--max-tokens、--max-total-tokens、--timeout、--command-timeout 控制轮数、单轮输出、总输出、任务时限和命令时限。Ctrl+C 取消并清理本任务的进程树。

交互终端直接回答审批；非交互调用等待 mana agent answer：
~~~powershell
python -m mana agent answer --run "运行目录" --id "问题ID" --approve yes
python -m mana agent answer --run "运行目录" --id "问题ID" --text "用户回答"
~~~

命令负载发送前先建立 Windows Job Object 所有权；POSIX 使用进程组。Windows 是本轮实机验收平台。

## 配置

~~~json
{
  "schema_version": 1,
  "model": {
    "family": "qwen",
    "format": "native-pack",
    "path": "./models/Qwen3.8-Flash-Next-GGUF-GSQ-RCO-Q2_0"
  },
  "execution": {
    "context": 16384,
    "cpu_threads": 16,
    "prefix_cache": true,
    "speculative": false
  },
  "commands": {
    "unit-tests": {
      "argv": ["python", "-m", "unittest", "discover", "-s", "tests", "-v"],
      "cwd": ".",
      "timeout_seconds": 60
    }
  },
  "network_domains": []
}
~~~

model.path 相对 profile 目录，命令 cwd 相对工作目录；argv 的 python 替换为当前解释器。支持已有实验 profile 的 model/execution，但不运行其 suite。读取工作目录根部 AGENTS.md 作为项目约定；不会递归自动导入任意目录的指令。

## MCP、浏览器和文档扩展

所有原生模型路径共用此工具层。扩展不会替换模型执行器或解码循环；模型仍需要正确地产生工具调用。协议回归通过不等于每个权重都完成了真实扩展任务。

个人工作台可通过「设置 → 工作台初始化」安装 OCR 和视觉工具。工具使用资源目录下的独立环境 .venv-agent-tools。若需要命令行一次性安装全部辅助工具和模型，请先激活工作台环境，然后在源码目录执行下列命令。

~~~powershell
python scripts/setup_agent_tools.py
~~~

文档工具默认开启。把文件放入登记的工作目录，在任务中直接指定相对路径，例如“读取 reports/result.pdf 第 2–4 页，比较其中的缓存命中率”。read_document 按页／段组／幻灯片／工作表读取，search_documents 按词项检索并返回出处。单文件上限 32 MiB；解析进程另有 512 MiB 内存和 60 秒时限；检索最多 100 个文件、每个文件前 100 个单元。输出会截断并标记；可继续分页。XLSX 返回保存的值及公式文字，不重新计算公式。read_document 本身只提取文字；扫描 PDF 和图片文字使用 ocr_document，图片内容使用 understand_image。不执行 Office 宏，不提供 Office／PDF 编辑。

MCP 和浏览器默认未配置；示例启动命令：

~~~powershell
python -m mana platform --agent-profile configs/agents/qwen-extensions.json --workspace "./examples/agent-demo"
~~~

示例包含本项目的离线 MCP echo 服务以及 http://127.0.0.1:3000 浏览器地址。它不会替你启动 3000 端口网站；按实际网站修改 origins。网页仍可选择任何已适配模型。

profile 的扩展配置示例：

~~~json
{
  "extensions": {
    "documents": true,
    "browser": {
      "origins": ["http://127.0.0.1:3000"],
      "channel": "msedge",
      "timeout_seconds": 30
    },
    "mcp_servers": {
      "example": {
        "argv": ["python", "examples/agent-extensions/mcp_server.py"],
        "cwd": "../..",
        "allowed_tools": ["echo"],
        "read_only_tools": ["echo"],
        "env_keys": [],
        "timeout_seconds": 30,
        "protocol": "auto"
      }
    }
  }
}
~~~

MCP cwd 相对 profile 文件目录；argv 是直接执行的参数数组，python 使用当前解释器。配置只能由操作者修改，任务文字不能新增服务器、工具或允许的站点。allowed_tools 必须逐项列出。read_only_tools 是操作者对副作用的声明，不采信服务自行提供的只读标签；非只读调用始终要求批准，ask 模式下所有 MCP 调用均批准后执行。只读任务禁止副作用调用。凭据可通过 env_keys 传入指定的本机环境变量；收据不保存变量值。服务本身作为可信本地程序运行，拥有当前用户权限。

支持 stdio、Streamable HTTP 和旧式双端点 SSE 的工具发现、分页和调用。在需要旧式握手的服务配置中指定 `"transport":"sse"` 和事件流 URL。客户端在流内发现同源消息端点，并按 JSON-RPC ID 接收回复。工具参数会经过 JSON Schema 校验。超时或断连后保留调用收据，供用户判断远端操作是否完成。

浏览器使用新建的独立无头会话，不读取用户浏览器登录状态。msedge 使用已安装的 Edge；chrome 使用已安装的 Chrome。选 chromium 时需事先在同一环境运行 python -m playwright install chromium。origins 按协议、主机、端口精确匹配，跳转和网络请求也检查允许范围；不支持上传、下载、密码填写、用户提供的 JavaScript 或新窗口。页面快照产生元素 ref，每次操作后刷新，旧 ref 拒绝执行。点击／填写／按键始终逐次批准；截图在网页工具结果中点击“查看截图”。主模型读取页面文字；启用辅助工具后，可以将 @artifact/截图文件名 交给 OCR 或图片理解。允许站点可能自己产生副作用，浏览器的只读限制只禁用交互和非 GET/HEAD 请求，不是对任意网站行为的保证。

文档解析、浏览器和 MCP 都纳入现有超时、取消、审批及调用收据；文件撤销不回滚浏览器或外部 MCP 服务的副作用。


## OCR、图片理解与向量检索

在 profile 的 extensions 内设置 ocr、vision、semantic 为 true 即可启用；configs/agents/qwen-extensions.json 已启用三项。工具层与模型架构无关，其他路径可使用相同配置。也可设置对象，例如：

~~~json
{
  "ocr": {"threads": 4, "timeout_seconds": 180},
  "vision": {"threads": 4, "timeout_seconds": 180},
  "semantic": {"threads": 4, "timeout_seconds": 180}
}
~~~

- ocr_document(path, start, count)：RapidOCR 的中文／英文 ONNX 模型，支持图片与扫描 PDF。返回文字、页码、文本框、置信度；最多 10 页。PDF 渲染坐标以返回的图片尺寸为准。识别结果可能漏字、丢空格，置信度不保证正确。
- understand_image(path, question)：独立 CPU 小型视觉模型 SmolVLM-256M，不改变主模型的文本执行器。返回视觉描述供主模型继续推理。当前模型以英文为主，适合粗粒度描述，会误判坐标、数量或细节；不是旗舰多模态模型，重要文字应另用 OCR 核对。
- semantic_search(query, path, limit)：本地多语言 MiniLM ONNX int8 向量，按掩码平均池化并归一化，以余弦相似度检索。中文问题可找英文资料。返回文件、页／段位置、原文片段和相似度，相似度不是概率。文件内容哈希和模型指纹驱动增量更新；删除或不可访问的文件会从本次范围的索引移除。

向量索引存放在 .agent-private/indexes，按工作区和搜索目录隔离；不发往外部服务。每次最多 100 文件、每文件前 100 单元、总共 4096 个文本片段，达到上限会标记 truncated。启用 OCR 时，扫描页与图片也可进入索引。它是本地规模的语义检索，不包含大规模向量数据库、重排器或自动网页爬取。

辅助模型保存在 .agent-models，下载脚本固定仓库 revision 并校验大小和 LFS SHA256；推理时禁止自动下载和远程 Python 代码。两份辅助模型合计约 653 MB，OCR 权重由项目工具环境内的 RapidOCR 包提供。环境依赖见 requirements-agent-tools.txt 与完整锁定文件 requirements-agent-tools.lock.txt。移动到另一台机器后重建虚拟环境，不复制绝对路径绑定的 venv。

辅助工具按需启动，在一次 Agent attempt 内复用，结束／取消后关闭；CPU 默认 4 线程，不使用 CUDA。Windows 进程树提交内存上限 8 GiB，Unix 使用 8 GiB 地址空间限制；单次默认 180 秒，可配置到 600 秒。图像最大 16 百万像素，文件最大 32 MiB。首次图片理解还包括模型加载时间。

网页“图片／文档附件”支持上传 8 MiB 以内的文件，保存到所选工作区 agent-inputs 下的随机文件名，避免覆盖同名文件；目录累计上限 256 MiB。也可直接指定已放在工作区的相对路径。上传入口沿用 Studio 鉴权；工具不能绕过工作区去读取其他项目的图片。

## 远程 HTTP / OAuth MCP

完整配置片段见 examples/agent-extensions/remote-http.json；替换成真实服务 URL、工具名、OAuth 客户端信息和 scope。HTTP 服务沿用 stdio 的 allowed_tools / read_only_tools、审批、超时、取消与收据。设置 transport 为 http 或配置 url 即可选用。仅允许 HTTPS，回环测试服务例外；不携带凭据跟随重定向。

认证可二选一：

- bearer_env：指定保存 Bearer token 的环境变量名；不允许在 profile 写明文 token 或任意认证 headers。
- oauth：授权码 + PKCE S256、state 防伪、resource 绑定、授权服务器发现、刷新 token。allowed_origins 必须列出可信授权服务的 origin，scopes 明确列出所需权限。不会自动采用服务新增的 scope。支持预注册 client_id；省略时尝试服务公开的动态客户端注册。不支持设备码、企业专用授权扩展及客户端 JWT 签名认证。

在网页“扩展工具”点击登录，再点击生成的授权链接，由用户在服务提供者页面完成登录和授权。回调只监听 127.0.0.1，登录限时 10 分钟；须在运行 Mana 的电脑上打开授权链接。预注册客户端应将 redirect URI 配成 http://127.0.0.1:端口/callback，并在 profile 中固定 callback_port。动态注册可使用随机回环端口。CLI 也可执行：

~~~powershell
python scripts/agent_mcp_auth.py --profile configs/agents/你的配置.json --server remote login
~~~

Windows token 由当前 OS 用户的 DPAPI 加密，保存在项目 .agent-private/oauth；Unix 使用 0700 目录和 0600 文件。模型、resolved.json、导出记录只看到配置和状态，不包含 token。断开会清除本地凭据，服务端已授予的权限可在服务账号中撤销。不要把 .agent-private 当作可分享的运行收据。

不自动重试超时／失联的工具调用；响应流关闭并不保证远端操作取消。401/403 要求重新登录或修正权限；会话过期不自动重放。支持 MCP 2026-07-28 的元数据与工具参数 HTTP header 映射，并兼容 2025 年的握手及会话。OAuth 使用回环模拟提供者通过流程验收；第三方服务仍需按其注册规则接入，不能据此宣称所有服务均兼容。

协议依据：[MCP Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http)、[MCP Authorization](https://modelcontextprotocol.io/specification/2025-11-25/basic/authorization)。模型来源：[SmolVLM-256M](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)、[多语言 MiniLM ONNX](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2)、[RapidOCR](https://github.com/RapidAI/RapidOCR)。

## 模型协议

| 路径 | 工具编排方式 |
|---|---|
| Qwen | 原生工具模板与 XML 调用；保留原生解码、自动缓存和前缀复用 |
| GPT-OSS 官方 / GGUF | 原生 Harmony commentary 调用；按调用 ID 配对历史工具结果 |
| DeepSeek V4 官方 / GGUF | 原生 DSML tool_calls，官方路径使用自带编码器 |
| DeepSeek V4.1 GGUF | 原生 DSML calls（与 V4 的语法分别解析） |
| MiniMax 官方 FP8 / GGUF | 原生 minimax:tool_call / invoke / parameter |
| MiMo 官方 / GGUF | 原生 tool_call / function / parameter |
| GLM 官方 FP8 / GGUF | 原生 tool_call / arg_key / arg_value |

默认 auto 选择模型原生协议。CLI 的 --protocol native 可显式要求原生协议；--protocol json 保留为人工选择的兼容模式。工具定义、assistant.tool_calls 和 tool 结果参与真实模板渲染及 token 计数；不会转为普通用户文字冒充原生工具历史。

所有协议共用工具名、字段、递归类型和权限校验。read_file 的 content 返回原文（CRLF 规范为 LF），起始行和返回行数放在独立字段，避免把显示行号误写入文件。调用不完整、重复参数、未知工具、无对应结果 ID 等情况拒绝执行；到达输出上限的轮次不会执行工具。格式错误最多连续修正三轮。MiniMax/GLM/DSML/MiMo 的字符串参数保留源代码缩进和首尾换行，不做 HTML 解码；Qwen 单独去除其模板添加的一层边界换行。思考部分不作为工具指令执行。

多调用历史按 ID 关联结果；Harmony 模板每条消息只表示一个调用，因此会展开为等价的逐调用历史。命令审批、只读模式、文件备份、撤销、任务取消和恢复使用同一套 harness，不随模型更换而绕过。

configs/agents/ 提供各路径的可编辑示例 profile，模型目录细化到权重版本。省略 RAM／显存预算时按当前可用资源自动分配，Windows 还读取当前适配器的 WDDM 可用预算并预留运行余量；实际选择写入 capacity.json，网页在支持该收据的路径加载后显示数值。预算表示受管理的模型容量，不是进程总占用硬上限，也不能阻止其他程序随后抢占显存。手动填写预算仍优先于自动计算。

MiniMax Q4 已用自动预算通过同一驻留模型的两次完整读／改／运行命令任务。GLM FP8 也已通过相同的两轮完整任务，示例已移除固定 18 GiB 显存设置，改用自动预算。

工作台和 CLI 默认按连续无进展时间判断超时。预填充 token 推进、生成新内容或工具返回有效结果，都会重新计时。等待用户批准或回答期间暂停计时。GLM 官方 FP8 的静默窗口为 7200 秒，MiniMax 原生及 MiniMax／MiMo 官方路径为 3600 秒，其余为 900 秒。显式传入 CLI `--timeout` 或任务 API 的 `timeout` 可限定整个任务的有效执行时间，续跑继承该设置。命令和网络连接各自的超时独立生效。

DeepSeek V4.1 / 共享 GGUF 执行器每轮最多生成 4096 tokens；其他 Agent 路径最多 8192。超过路径输出上限时在提交阶段明确拒绝，不等模型加载后报错。这是单轮输出上限，不是上下文长度上限。

上下文管理默认采用工具输出归档、结构化语义摘要、近期原文保留和按需历史回读。摘要由当前驻留模型执行，计入共享 token 预算及模型耗时；用户原文要求与固定任务笔记受保护。可选择仅规则清理或关闭压缩；仍放不下时返回 context_limit。详见 [上下文管理与可靠性](agent-context.md)。

每个工具调用写入开始／结束收据，恢复时补齐已完成结果。执行状态不明确的操作只报告“可能已执行”，不会直接重放；模型需检查当前文件和结果。

## OpenAI 风格工具 API

模型服务的 /v1/chat/completions 支持 tools、assistant.tool_calls 和 tool 消息，返回调用但不替客户端执行工具。支持 tool_choice=auto/none、文本内容、简单 JSON Schema 对象/数组/基础类型/enum；不支持强制指定函数、$ref、任意 Schema 组合或多模态。

stream=true 时，工具调用在完整生成并通过校验后作为 delta.tool_calls 返回，随后发送 finish_reason=tool_calls；不发送尚未完成的可执行参数片段。普通文本聊天仍使用原有逐 token 流。

本地 Agent API：
- GET /api/agent/info、GET/POST /api/agent/sessions
- GET/POST /api/agent/sessions/{id}
- GET .../events?cursor=字节偏移、.../changes、.../export
- GET .../artifacts/{attempt}/{name}：本会话发布的文档、图像、SVG 源文件及预览，沿用相同鉴权
- POST .../continue、.../cancel、.../answer、.../rollback
- GET/POST /api/agent/extensions：操作者提供方配置
- POST /api/agent/uploads：显式上传图片／文档附件
- GET /api/agent/oauth/{server}，POST .../start、.../disconnect：操作者登录／状态／断开

沿用模型服务的密钥、Host 和 Origin 检查。局域网必须配置 API 密钥。这是单用户本地服务，不包含多租户账户或隔离容器。
