# Research Agent 更新日志 · Changelog

## 2026-12-07 · 自主研究、持久化证据与可复现实验

本次更新基于 `2cb5a35`（Complete Research Agent phase 1 reliability and deployment）。在已有 API、任务队列、结果持久化和部署基础上，新增有限自主研究流程、可版本化的文献与正文证据，以及用于比较审查策略的实验工具。

| 模块 | 相比上一提交的主要提升 |
| --- | --- |
| 自主研究与工具调用 | 普通研究路线之外增加自主模式。模型可在受限轮数内查找文献、读取摘要或正文证据，并根据缺口补查。按阶段从白名单加载文献调研、证据溯源、研究设计、批判性审查和报告撰写五个 Skill。支持结构化 JSON 动作与原生 Function Calling，自动模式依据已验证的供应商能力选择协议。两种协议共用工具参数、证据编号、使用权限、预算和检查点校验。 |
| 持久化文献库与检索复现 | PostgreSQL 增加文献版本、embedding 缓存、候选池和排序记录。检索结合全文索引、向量召回和确定性重排。支持复用已保存检索、主动刷新及固定指定快照。切换生成或评审模型时可沿用同一份排序，更换 embedding 配置时可在同一候选池上建立新排序。用户的查询入口和排序快照按所有者隔离。 |
| 正文证据与按缺口补查 | 受限 PDF 下载与本地版面解析新增跨页文本切片、表格与图表位置、OCR 和定位信息。证据从摘要、正文等可用来源提取，正文不可用时保留来源范围。外部补查先使用库内候选，必要时通过现有文献来源扩充，并生成保留父快照和原论文编号的子快照。被截断的工具读取提供待续读 ID 和续读参数。 |
| 审查、交付与异常恢复 | 普通流程增强声明核验及补证路径。自主流程保存结构化研究规格、最终稿、证据和审查轨迹，修订后同步规格与正文，并在交付前校验已读引用、证据范围和未解决缺陷。任务失败或中断时可从按所有者隔离的接口读取已保存的部分产物。检查点记录提供商请求及工具结果，恢复流程可复用确认完成的步骤。 |
| 多供应商模型与用量 | 模型目录支持分别选择生成、评审和 embedding 模型，并按供应商路由。客户端按能力使用 JSON Schema 或 JSON 模式，对已知返回形状做兼容处理并继续本地校验，记录响应格式和提供商用量。普通任务的 Token 上限可配置，显式实验和工具探测继续使用专门预算。 |
| 批量评测与 Phase 2 | Web 批量实验支持提交、查询、取消和共享同题候选池。离线 A–D runner 在相同冻结初稿与证据上，对比现有审查与专项审查，以及顺序与并行执行。默认计划为 8 题、4 组、每组 2 次，共 64 次。提供无付费预检、准备稿检查点、受控续跑、逐试次报告与人工盲评导出。 |
| Web 界面与部署 | 前端增加中英文切换、模型配置、检索版本选择、自主协议设置、批量实验视图、部分结果和证据诊断。部署加入本地 Compose/Caddy 配置、pgvector 与共享全文卷。更新环境模板、迁移说明、快照回放与文献库维护文档。 |
| 回归与基线 | 新增覆盖自主工具、全文、检索排序、模型响应契约、部分结果、批量实验和预算的测试。D1 基线清单记录源码与检索快照的文件哈希，历史回放题表与恢复记录可用于后续对照。 |

**验收范围。** 前端生产构建通过。D1 后端同步测试 12 项通过，4 项 PostgreSQL 用例跳过。Phase 2 无付费预检验证了 64 次试验计划。完整异步测试、此次数据库恢复与端到端验证仍待补齐。自主路线当前校验已读引用 ID 与交付条件，语义声明核验仍待实现。本地重排器为可选配置，完整 A–D 结果与独立人工留出评估仍待完成。

相关文档：[自主补查](backend/docs/autonomous_external_retrieval_zh.md) · [持久化检索](backend/docs/durable_rag_zh.md) · [Phase 2 实验](backend/docs/phase2_review_experiment_zh.md) · [D1 验证记录](backend/baselines/20261207-p0/D1-progress.md)

## 2026-12-07 · Autonomous research, durable evidence, and reproducible experiments

This update builds on `2cb5a35` (Complete Research Agent phase 1 reliability and deployment). It extends the existing API, job queue, persisted results, and deployment stack with a bounded autonomous workflow, versioned literature and full-text evidence, and tools for comparing review strategies.

| Area | Main improvements since the previous commit |
| --- | --- |
| Autonomous research and tool calls | An autonomous mode can search for papers, read abstracts or full-text evidence, and follow up on evidence gaps within bounded planning rounds. Five allowlisted skills supply stage-specific instructions for literature research, evidence grounding, research design, critical review, and reporting. Structured JSON actions and native function calling share argument, evidence ID, access, budget, and checkpoint checks. Auto mode selects the protocol based on verified provider capability. |
| Durable literature and retrieval replay | PostgreSQL now stores paper versions, embedding caches, candidate pools, and ranking records. Retrieval combines full-text indexing, vector recall, and deterministic ranking. Users can reuse, refresh, or pin a retrieval snapshot. Generation and reviewer model changes can reuse the same ranking. A different embedding configuration can rank the same candidate pool separately. Query heads and ranking snapshots are owner-scoped. |
| Full-text evidence and follow-up retrieval | Bounded PDF fetching and local layout extraction support cross-page text chunks, table and figure locations, OCR, and source pointers. Evidence records preserve whether support comes from an abstract or accessible body text. Follow-up retrieval checks the local library first and can consult existing literature sources when needed. Child snapshots preserve the parent reference and existing paper IDs. Truncated tool reads expose omitted IDs and continuation arguments. |
| Review, delivery, and recovery | The standard workflow extends claim auditing and targeted evidence supplementation. The autonomous workflow saves the structured research specification, final draft, evidence, and review trace. Revisions synchronize the specification with the final text. Delivery checks cover citations to read materials, evidence scope, and unresolved review issues. An owner-scoped endpoint exposes saved partial artifacts after interruption or failure. Checkpoints capture provider calls and tool results so recovery can reuse confirmed steps. |
| Model providers and usage | A model catalog routes independently selected generation, review, and embedding models to configured providers. The client uses JSON Schema or JSON mode according to model capability, normalizes known response shapes before local validation, and records response-format and provider usage diagnostics. Standard-job token limits are configurable. Explicit experiments and capability probes retain their own budgets. |
| Batch evaluation and Phase 2 | The web batch flow supports submission, polling, cancellation, and a shared candidate pool per topic. The offline A–D runner compares existing and specialty reviews under sequential and parallel execution with the same frozen draft and evidence. The default plan covers eight topics, four conditions, and two repeats per condition, for 64 trials. It supports no-call preflight, draft preparation checkpoints, controlled resume, per-trial reports, and blinded human-review exports. |
| Web interface and deployment | The frontend adds Chinese and English switching, model selection, retrieval version controls, autonomous protocol settings, a batch view, partial results, and evidence diagnostics. Deployment adds local Compose and Caddy configuration, pgvector, and a shared full-text volume, with updated environment templates and guides for migration, replay, and library maintenance. |
| Regression coverage and baseline | Added tests cover autonomous tools, full text, retrieval ranking, model response contracts, partial results, batch experiments, and budgets. The D1 baseline manifest records source and snapshot hashes. The historical replay index and restore record support future comparisons. |

**Verification scope.** The production frontend build passed. The D1 backend run passed 12 synchronous tests and skipped four PostgreSQL cases. The no-call Phase 2 preflight verified the 64-trial plan. The full asynchronous suite, a fresh database restore, and end-to-end validation remain pending. The autonomous path checks read citation IDs and delivery conditions. Semantic claim verification remains pending. The local reranker is optional. Full A–D results and independent human holdout evaluation remain pending.

Related documentation: [Follow-up retrieval](backend/docs/autonomous_external_retrieval_zh.md) · [Durable retrieval](backend/docs/durable_rag_zh.md) · [Phase 2 experiments](backend/docs/phase2_review_experiment_zh.md) · [D1 verification](backend/baselines/20261207-p0/D1-progress.md)
