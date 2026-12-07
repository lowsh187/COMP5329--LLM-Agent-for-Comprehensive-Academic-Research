# 阶段 2 离线审查对照

## Windows 一键运行（推荐）

项目根目录提供 `scripts/run-phase2.ps1`，使用已有 Docker 后端镜像运行，不需要本机安装 Python 依赖。先启动 Docker Desktop；若尚未构建项目镜像，先运行本地 Compose 构建。脚本不重启网站服务，也不修改当前网站的默认模型。

实验设置在 `backend/experiments/phase2.json`，默认组合为 `qwen4-max` 生成/两个审查角色/修订及独立终稿评分，`qwen3.7-text-embedding` 做准备阶段聚类。评分采用单独调用，只读取题目、终稿及证据，不读取审查反馈；生成和评分使用同一型号，仍需人工及留出集验证。模型名使用 `model_catalog.json` 中的 `id`，必须已启用并在 `backend/.env` 中配置好供应商连接。可以修改这个 JSON 或复制一个配置文件用于不同模型组合；四个变体共享同一组配置。密钥只放 `.env`，不要写入实验 JSON。

当前默认预算：每道初稿准备最多 500,000 Token、100 次模型调用；每次 A–D 试验最多 500,000 Token，分成每个审查 125,000 Token（各一次调用）、修订/核验/最终评分共用 250,000 Token（最多三次调用）。分区之间不转移未使用额度。每次文本调用输出上限 4,096 Token，每道准备及每次试验限时 1,200 秒，单次请求限时 90 秒。Token 按输入和输出合计计量，供应商未返回用量时使用保守估计；调用前估算、调用后记账，因此这些限制并非供应商侧的金额硬封顶。8 道准备加 64 次试验的名义 Token 额度合计为 36,000,000，不是预计实际消耗，也未设置独立的全实验金额上限。

在项目根目录用 PowerShell 执行，第一次只检查配置和列出 8 道题，不调用模型：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1
~~~

正式执行（会产生模型费用），自动生成 8 份冻结初稿，再运行 64 次 A–D 试验：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1 -Live
~~~

首次接入或更换供应商时，可先只准备第 1 道完整初稿（会调用真实模型，但不运行 A–D）。使用同一输出目录续跑时会复用这份已完成初稿：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1 -Live -PrepareOne -Output .\experiment-results\phase2-qwen-schema-v4
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1 -Live -Resume -Output .\experiment-results\phase2-qwen-schema-v4
~~~

初稿准备中的每次调用还会保存到 `preparation/01.steps.json` 等文件，便于核对已完成响应与未知调用。初稿完成后才标记为可由批量入口复用；未知或失败记录仍需检查，不会自动重试。它们只在本地忽略目录保存，请按研究资料管理。

中断后保持相同配置、代码、模型目录和输出路径，断点续跑：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1 -Live -Resume
~~~

指定不同配置及新输出目录：

~~~powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-phase2.ps1 -Config .\backend\experiments\phase2.json -Output .\experiment-results\another-run -Live
~~~

默认结果在 `experiment-results/phase2-development/`，该目录已忽略 Git 提交：

| 文件 | 用途 |
| --- | --- |
| `plan.json` | 固定模型、预算、代码版本及 8 道题的快照校验值 |
| `preparation/01.json` 等 | 逐题初稿准备记录；已完成的初稿不会重复生成 |
| `frozen.json` | 所有变体共用的 8 道题冻结输入 |
| `results/01-1-A.json` 等 | 64 次试验的稿件、审查、评分、耗时和调用记录 |
| `results/summary.json` | 分组汇总、配对分差和置信区间 |
| `trials.csv`、`report.md` | 可直接查看的逐试次表格与实验报告 |
| `completion.json` | 64 次中已评分、失败及未知结果数量 |
| `results/human_review.csv` | 人工盲审表；不要把同目录的解盲文件交给评审者 |

不同试验顺序运行，只在 B、D 的两个审查内部并行。脚本检查已有配置一致性并锁定输出目录，禁止同时写入同一实验。已记录的失败或计费结果未知的试次不会自动重试。若初稿准备中断，已完成题可复用，但未知题会阻止续跑；先检查供应商费用与记录，再决定新开实验，不要直接删除未知记录并重试。64 次并非 64 次 API 调用，另外还有初稿生成、修订、核验和评分；Token 预算不是金额硬上限，金额上限需在供应商控制台设置。

若有失败，仍会生成汇总并返回非零退出码；不要把缺失结果当作全部通过。完成后还需人审和独立留出集评估，脚本不会自动宣布方案通过质量验收。

## 原始 Python 入口

### Qwen 响应格式诊断

某些 Qwen 调用可能返回 HTTP 200，但 JSON 最外层为数组。客户端仅对字段与当前阶段明确匹配的数组做外层包装兼容，不修改论文摘录、审查内容或分数，并在调用记录保存 `response_json_type` 和 `response_normalization`。后续论文 ID、原文摘录、审查位置和七项评分校验仍执行。未知数组、损坏 JSON、空内容及输出截断会记录 `response_error`，实验立即停止，避免继续生成回退稿后浪费调用。初稿失败记录的 `calls` 保存安全诊断和 Token 用量，不保存原始响应正文或密钥。

Qwen4-Max 现已启用 `supports_json_schema=true`。对于提示词中有明确 JSON 示例的阶段，以及独立终稿评分，客户端发送 `response_format.type=json_schema`、`strict=true`，约束对象字段和嵌套类型，再在本地校验同一结构。各 A–D 变体使用相同规则，不通过约束的结果不会直接进入质量评分。没有明确示例的提示仍使用普通 JSON 模式。[千问官方接口说明](https://docs.qwencloud.com/api-reference/chat/openai-chat)

更新代码后配置指纹会改变。此前在准备阶段失败的实验请保留原目录，使用新输出目录开始；不要删除未知结果记录或修改原指纹强行续跑。

从 `backend` 执行。先生成一次开发集初稿，再用同一个冻结输入文件执行 A–D。两个命令都会调用真实模型，沿用阶段 1 的模型和预算配置。输出目录或文件需为新路径。

~~~powershell
python -m app.review_experiment --prepare --output ./phase2-frozen.json
python -m app.review_experiment --input ./phase2-frozen.json --review-model YOUR_REVIEW_MODEL --output ./phase2-results
~~~

首轮从已归档基线按清单顺序取前 8 道真实题。冻结输入记录文献版本、初稿、两个现有节点的实际提示和修订上下文。每道题四组各跑两次。四组共用修订器、原文摘录、盲评规则和预算上限。

| 变体 | 审查 | 执行顺序 |
| --- | --- | --- |
| A | 现有不良模式检查、声明与证据对齐检查 | 串行 |
| B | 与 A 相同 | 并行 |
| C | 实验设计审查、证据与贡献审查 | 串行 |
| D | 与 C 相同 | 并行 |

专项审查每个角色最多提交两条修改，每条须有可在稿件中找到的位置、修改依据和可执行建议。修订器负责合并反馈，至多处理两项阻塞缺陷。复验不通过时保留初稿。结果按试次记录 Token、耗时、峰值并发、失败和独立评分。汇总包含 p50、p95 及按题聚合的 B−A、C−A、D−C 配对分差。

首轮用于确认值得继续的配置。留出集必须另选未参与调参的题目。阶段 2 的真实跑分、人工检查及留出集评估尚未执行。

## 中断恢复与人工检查

输出目录包含执行配置和逐试次结果。中断后使用同一模型、配置和冻结输入恢复，已保存的成功或失败试次都会跳过。标记为 `interrupted_outcome_unknown` 的试次需人工检查费用和结果后决定是否另开实验。

~~~powershell
python -m app.review_experiment --input ./phase2-frozen.json --review-model YOUR_REVIEW_MODEL --output ./phase2-results --resume
~~~

运行完成后，`human_review.csv` 提供打乱顺序后的稿件、题目和源摘要，供人工填写任务覆盖、无依据声明、错引、对照设计及贡献差异。将 `human_review_key.json` 留给分析者，评审者只读取 CSV。汇总会按题先平均两次分差，再用固定种子的 2000 次 bootstrap 计算 95% 区间。缺失配对数量和供应商失败须同时报告。

## 留出验证

准备一个 JSON 数组，包含 20 个未参与调参的题目及其检索快照。每个对象采用现有快照格式，含 `snapshot_id`、`topic` 和 `papers`。入口会检查题目及快照是否与开发集重复，再冻结初稿和审查输入。人工仍须确认语义相近题目和数据来源没有造成泄漏。

~~~powershell
python -m app.review_experiment --prepare --snapshots ./holdout-snapshots.json --output ./phase2-holdout.json
python -m app.review_experiment --input ./phase2-holdout.json --review-model YOUR_REVIEW_MODEL --output ./phase2-holdout-results
~~~

## 运行前确认的验收条件

- B 对 A 的质量非劣范围、最低延迟收益和可接受失败率需在真实实验前确定。结合人审任务覆盖、错引、费用和 p95 决定是否纳入并行调度。
- C 或 D 的候选晋级目标沿用方案建议，留出题平均配对增益至少 3 分且 95% 区间下界高于 0。覆盖、错引及失败率的可接受变化需预先确定。
- `summary.json` 提供 A–D 成本、失败率、限流次数及 B−A、C−A、D−C、D−A 的配对统计。任何组的缺失和中断试次都需纳入判断。
- 若仅困难题获益，先按缺证据或方法约束等可观察条件验证触发规则。通过留出验收后再创建多 agent 实验分支。

这些统计支持人工决策。当前尚无真实模型结果，可确认的交付是实验代码和本地模拟验证。
