# 质量评测、统一实验协议与性能回归

三个入口共用同一执行合同：`mana_engine.api` 提供设置、能力查询和模型会话，evaluation/ 组织测试与评分。新的 harness 不替换模型内核，也不重新量化权重。

## 直接运行

在 `mana-engine/` 目录执行以下命令。先将 `examples/evaluation/qwen-q2.json` 的 `model.path` 指向本地权重目录。

~~~powershell
python -m mana eval plan --config examples/evaluation/qwen-q2.json
python -m mana eval run --config examples/evaluation/qwen-q2.json --output runs/my-qwen-baseline
~~~

一次运行包括加载、每个 case 的预热、正式重复、输出保存与评分。结果目录必须不存在，避免覆盖历史证据。默认不设进程硬上限，RAM/GPU 留空表示自动规划。在 Linux 上，`measurement.process_limit_gib` 通过 systemd 用户会话给评测进程及其子进程设置 cgroup v2 的 `memory.max`，同时设置 `memory.swap.max=0`。计入该 cgroup 的文件缓存也占用这份预算。

`examples/evaluation/` 提供 Qwen 和 MiniMax 两份示例配置。`mana eval plan` 检查协议与路径，执行推理请使用 `mana eval run`。

使用同一模型与执行设置启动无界面的模型服务：

~~~powershell
python -m mana model-worker --profile examples/evaluation/qwen-q2.json
~~~

模型服务使用配置中的 model/execution。需要交互时，运行 `mana platform --worker-url http://127.0.0.1:8080` 打开工作台。带进程硬限制的实验配置应通过 mana eval run 执行。

## 配置与数据集

schema_version=1。相对路径都相对配置文件解析。

~~~json
{
  "schema_version": 1,
  "name": "example",
  "model": {
    "family": "qwen",
    "format": "native-pack",
    "path": "../../models/Qwen3.8-Flash-Next-GGUF-GSQ-RCO-Q2_0"
  },
  "execution": {
    "context": 8192,
    "cpu_threads": 16,
    "ram_gib": null,
    "gpu_gib": null,
    "prefix_cache": false,
    "speculative": false
  },
  "suite": "../../platform/launcher/data/evaluation/smoke-v1.jsonl",
  "measurement": {
    "warmups": 1,
    "repeats": 3,
    "timeout_seconds": 7200,
    "process_limit_gib": null
  }
}
~~~

model：family / format / path，可选 draft_path 与 checkpoint_id。量化版本比较要求两边声明相同 checkpoint_id（例如 Qwen3.8-Flash-Next）；这是原始检查点标识声明，不代替权重结构或来源审计。DSpark 需要显式提供存在的草稿文件。能力在预检结果和 工作台模型 API 的 capabilities 中登记；它表示后端有接口，不表示任意权重已认证。

suite 是 JSONL，也可以改为内联 cases，二者只能选一个。每行生成任务的形式：

~~~json
{"id":"math-001","category":"reasoning","kind":"generate","messages":[{"role":"user","content":"17乘23是多少？只回答整数。"}],"max_tokens":64,"metric":"number","reference":{"value":391}}
~~~

支持 exact（Unicode/大小写/空白归一化，可接受答案列表）、number（atol/rtol）、json（结构和值严格匹配）、contains_all。不会从长篇错误答案里自动抽取一个数字当作答对，也不使用另一个模型猜测得分。思考过程和最终答案分别保存，只有最终答案参与评分；输出预算耗尽且只有思考文本时记为未答对。

无 metric 的生成 case 默认参与性能回归；有 metric 的质量题默认只做质量/一致性对照，以免把一两个输出 token 的速度作为稳定性能证据。可用 performance=true/false 显式改变。

target_input_tokens 指定实际聊天模板之后的输入目标；按当前 tokenizer 填充背景文本并保留原问题，允许最多短 8 tokens，结果记录实际数量。它会真正执行预填充；不把单纯配置上下文容量当作长上下文测试。长检索测试可在 system 消息放入待检索内容，在 user 消息前填充干扰材料。

内置 smoke-v1 有知识、算术、顺序推理、代码追踪、JSON 输出、短检索、4K 检索与4K解码八项。这是工程回归数据集，不是 MMLU、HumanEval 或模型能力认证。代码题当前测试代码理解，不执行模型生成的程序。需要公开基准时，将其受许可的数据和评分协议转换为 JSONL；复杂代码执行仍需要独立沙箱评测工具。

## 困惑度与执行一致性

概率任务：

~~~json
{"id":"document-001","category":"perplexity","kind":"likelihood","text":"The capital of France is Paris."}
~~~

当前概率接口覆盖 TinyMoE 参考路径和原始 safetensors 的共享 HF 路径（GPT-OSS、MiniMax FP8、MiMo、GLM）。HF 直接调用现有 session.forward，不调用其他模型代替评分。

口径：原始文本，不套聊天模板、不额外插入 BOS；第一个 token 只作条件，从第二个 token 开始累计负对数概率。文档之间重置 KV，超过上下文直接拒绝，不静默截断。汇总按被评分 token 数加权；重复同一文档不增加其语料权重。保存逐 token NLL 与 IDs。该单 token teacher forcing 循环只用于质量诊断，其耗时不作为原生生成速度。

Qwen、DeepSeek 原生 worker、GGUF 当前未提供这一概率接口，结果明确为 unsupported，整个运行标为 incomplete，退出码非零。它们仍能完成生成任务质量评测。短文 PPL 不代表整体模型质量。

## 对照与回归

~~~powershell
python -m mana eval compare --baseline runs/my-qwen-baseline --candidate runs/my-qwen-candidate --mode regression --output runs/my-qwen-comparison.json
~~~

三种模式：

- regression：同权重、格式、磁盘路径、资源设置、测量协议和环境的性能/质量回归。还核对实际专家缓存容量、实际输入输出 token 数和前缀复用量。
- executor：同权重执行一致性，核对生成 IDs；有概率记录时比较逐 token NLL。允许执行设置不同，差异不自动等同于模型质量下降。
- quantization：同模型家族、同测试集的权重版本质量对照；允许权重和格式不同，不把它混成执行器速度回归。PPL 只有实际 tokenization 一致时才比较。结果只是相对所选基线，不自动称为“原版质量百分比”。

基线拥有阈值，候选配置不能放宽它。默认：至少3次正式重复；变异系数超过15%判为不确定；解码下降10%、TTFT增加15%、内存峰值增加10%为容忍边界。性能采用按相同重复索引配对的 median ratio 和固定种子的 bootstrap 区间，样本少时区间粗糙；不将其解释为硬件保证。SSD读取另外使用10%和1 MiB绝对门槛。质量默认不允许下降，PPL默认允许2%增加，逐 token NLL 默认容差0.001。

结果有 pass / fail / inconclusive / not_comparable。缺测、失败、重复数不够、缺失 IDs、未知指标、tokenization 不同、预算不同、背景负载和统计波动都有明确处理。pass 仅表示在该测试集和容差下未发现回归。

自动容量适合日常使用；严格对照建议用固定专家缓存配置。固定缓存预算不等于进程 RAM/显存硬上限。自动模式即便只差几个专家槽位，也不应归因为某个代码优化的性能收益。

将自己的对照配置保存为 my-qwen-regression.json 后，运行以下命令自动比较。

~~~powershell
python -m mana eval check --config my-qwen-regression.json --baseline runs/frozen-baseline --output runs/new-candidate
~~~

多配置串行执行，某模型失败后保留记录并继续其他配置：

~~~powershell
python -m mana eval matrix --configs examples/evaluation/qwen-q2.json examples/evaluation/minimax-iq2.json --output runs/my-matrix
~~~

退出码：执行成功/回归通过0；检测到回归1；执行未完成、不确定或不可比2。mana eval run 的0只表示全部请求完成，不表示题目全答对；质量判断见报告和 compare。

## Qwen 执行设置

Qwen 的 CPU 与 CUDA 量化专家内核存在舍入差异。对照运行时固定权重、输入、显存与主存预算、分块和 CPU 配额，并记录实际执行计划。可用参数见 Qwen 推理指南 (Mana Engine docs/qwen.md)。
