# Agent 上下文管理与可靠性

适用于 Mana 的 Agent CLI、工作台 Agent 与子 Agent；普通聊天与无状态推理 API 不会替客户端修改消息历史。

## 默认流程

1. 每轮先接收用户补充要求，更新当前计划、笔记和固定约束，再确定本轮工具定义。
2. 使用执行器实际的聊天模板与 tokenizer 计数，包含工具定义；预留本轮输出和 64 token 余量。
3. 达到上下文容量的 85%，或已无法容纳预留输出时，先归档并缩短旧工具输出。保留结果状态、头尾预览和可分页回读的引用。
4. 清理后仍超过目标容量（默认 60%）时，使用当前驻留模型生成结构化摘要：目标、约束、决策与理由、进展、未解决问题、下一步。历史过大时分批摘要，后批继承前批摘要。
5. 保留系统指令、原始任务、所有尚在历史中的真实用户消息、当前任务状态以及最近两轮模型/工具记录。若单次新工具返回就造成硬溢出，也可归档近期的大工具输出；调用 ID、状态和完整原文仍保留。不会截短用户要求来强行继续。
6. 重新按真实 tokenizer 计数。未缩小的候选不采用；受保护内容仍放不下时明确返回 `context_limit`，保留完整原始记录。

摘要不开工具，不执行其中的动作。输出不完整、JSON 状态字段无效、推理失败或摘要预算用尽时，采用标记过的摘录回退，保留最近一次有效语义摘要和历史引用。摘要最多生成 3 次/任务尝试（可配置），每次默认 1024 输出 tokens，同时受模型单轮上限、任务总预算和主/子 Agent 共享预算约束。丢失推理响应、无法取得用量时按预留输出预算保守计账，并记录 `summary_usage_estimated`。

语义摘要仍有损，可能误记结论。固定笔记和摘要都不是权限授予或成功凭证；精确数据应回读工具收据、原文或重新核查。保留所有真实用户原文是当前的保守策略，用户消息自身累计过大时仍需要增大上下文或显式缩短任务。

## 历史、状态与工具

- `search_history(query, limit=8)`：对归档消息进行关键词搜索，返回 `h:<ID>:<消息序号>` 引用与片段。
- `read_history(reference, offset=0, max_chars=6000)`：按引用分页取回原文，单页最多 12000 字符。无法传入任意文件路径。
- `pin_context(key, text)`：更新固定约束或决策笔记；建议写明来源。同一个 key 可更新，空文本删除。最多 32 条、共 12000 字符，每条最多 2000 字符。
- `update_plan` 和 `remember`：每轮同步到模型可见的任务状态，续聊继承。用户通过 `ask_user` 提供的回答也保留为真实用户消息。
- `search_tools(query, limit=5)`：可用工具超过 32 个时，默认只发送常用工具和发现工具。查询选中的工具在下一轮加入定义；仍通过原有权限、路径和参数校验。已调用且仍在历史中的工具定义会保留。

历史搜索仅覆盖本任务及最多 32 层显式续聊祖先；不搜索其他会话、工作区或兄弟子任务。每次搜索最多扫描 128 个归档、32 MiB 内容，达到上限明确标记 `truncated`。这是一套有界关键词回读机制，并非全自动语义记忆或跨项目知识库。模型根据缺失信息主动调用回读工具。

## 配置

新任务默认启用，无需下载摘要模型或配置外部服务。CLI 可覆盖模式：

```powershell
python -m mana agent run --profile configs/agents/qwen-q2.json --workspace <项目目录> --task "检查项目" --context-mode auto --summary-tokens 1024
```

`--context-mode rules` 不执行额外摘要推理；`off` 关闭自动压缩，但保留容量检查。`--tool-discovery full` 始终发送所有启用的工具定义。

Agent profile 支持以下顶层设置，省略时使用默认值：

```json
{
  "context_management": {
    "mode": "auto",
    "trigger_fraction": 0.85,
    "target_fraction": 0.60,
    "keep_rounds": 2,
    "summary_tokens": 1024,
    "max_summary_calls": 3
  },
  "tool_discovery": "auto"
}
```

使用 Agent profile 或 CLI 配置上下文压缩与工具加载方式。摘要用量已计入模型总用量。

## 失败与恢复

- 用户的补充要求先持久保存，再进入模型。恢复时按消息 ID 补齐未入 checkpoint 的要求，避免丢失或重复。
- 工具开始/结束收据保持原有持久化。工具意外异常被转换为配对结果，并注明操作状态可能未知；不会自动重试有副作用的操作。
- 同一个工具与参数连续失败 3 次时反馈纠错提示，5 次时以 `step_limit` 结束。成功结果及正常轮询不触发该规则。
- 主/子 Agent 继续共用串行模型调度、总输出预算、取消机制和权限边界。摘要也经过同一调度器。
- 原有命令时限、进程树清理、协议完整性检查、审批、只读模式、文件备份及撤销机制保持有效。

主要记录：`history/*.json`、`task-state.json`、`context-state.json`、`summary-*.json`、`context-overflow.json`、`checkpoint.json` 与 `events.jsonl`。摘要源保留为归档引用，模型原始摘要输出保留在 `summary-*.json`。

## 验证范围

`tests/test_agent_context.py` 覆盖容量检查、摘要失败、分批及重复压缩、语义状态回退、近期大工具输出、原文约束、历史分页和会话隔离、恢复与去重、预算、工具发现和重复失败保护。全路径集成覆盖 Qwen、GPT-OSS、DeepSeek、DeepSeek V4.1、MiniMax、MiMo、GLM 的工具协议以及兼容 JSON 模式。

这些测试使用脚本化模型输出验证 harness 机制，调用实际文件、状态和 API 代码，不加载模型权重。浏览器验收使用禁用 GPU 的无头 Edge 和独立测试服务。真实模型的摘要保真度、长任务成功率和总体延迟尚需另做对照评测；本次没有加载推理模型或更改正在运行的推理实验。

## 设计依据

采用已有成熟框架公开的分层上下文管理方式，并根据本地 OOC 推理成本限制摘要频率与预算：

- [LangChain 摘要与上下文编辑中间件](https://docs.langchain.com/oss/python/langchain/middleware/built-in)
- [Anthropic：摘要、工具结果清理与持久记忆](https://platform.claude.com/cookbook/tool-use-context-engineering-context-engineering-tools)
- [OpenAI：Compaction](https://developers.openai.com/api/docs/guides/compaction)

这里实现的是可审查的文本状态摘要，不能等同于服务商内部的不透明 compaction 表示。
