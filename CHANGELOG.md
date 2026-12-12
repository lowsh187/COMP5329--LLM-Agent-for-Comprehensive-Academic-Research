# Research Agent 更新日志 · Changelog

## 2026-12-12 · 本次推送汇总 / Push summary

基线 / Baseline: `ff2353e` (`origin/reliability-upgrade`)

### 中文

- 自主研究流程升级至 v11。保存分阶段证据与研究设计，按章节应用和复核补丁，尝试压缩超长修订稿。结构化起草失败时尝试单提示词生成，必要时保留工作稿。评分可单独完成。
- 加强证据交付与模型响应处理。支持正文证据不足时降级，记录论断核验及引用状态，改进 Qwen 和 OpenAI 的结构化输出、字段校验与失败重试；提供可配置的模型调用与嵌入上限。
- 新增账号范围内的「运行管理」页。默认展示异常，正常日志可展开。记录已有诊断字段、响应类型、校验字段和降级措施，并预留强化学习实验入口。
- 加入 D7/D8 历史任务兼容检查、固定证据回放、研究质量说明和回归测试。

验证：后端 171 项测试，161 项通过、8 项跳过、2 项预期失败；前端生产构建通过。本次未重新运行 Docker 集成测试或真实模型评估。

### English

- Upgrade the autonomous research workflow to v11. Persist stage-level evidence and study designs, apply and review section patches, and attempt to compress overlong revisions. Fall back to single-prompt generation or save a working draft when structured writing fails. Scoring can complete independently.
- Improve evidence delivery and model response handling. Support limited delivery when full text is unavailable, record claim and citation verification, strengthen Qwen and OpenAI structured responses and validation retries, and expose configurable model and embedding call limits.
- Add an account-scoped run management page. Show exceptions by default and let readers expand normal logs. Surface existing diagnostic notes, response types, validation fields, and fallback actions. Reserve space for reinforcement learning experiments.
- Add D7/D8 historical-job compatibility checks, fixed-evidence replay, quality notes, and regression tests.

Verification: 171 backend tests ran with 161 passing, 8 skipped, and 2 expected failures. The frontend production build passed. Docker integration and live-model evaluation were not rerun for this push.

## 2026-12-09 · 暂定提案、排程与运行管理

设计问题进入暂定提案和评分流程。结构化起草失败时，优先尝试单提示词生成，再保存可核对的工作稿。由结构化排程渲染主要评估时间。运行管理页展示当前账户的阶段异常、降级措施和处理结果，并预留强化学习实验入口。

## 2026-12-09 · Provisional proposals, schedules and run management

Continue drafting and scoring when study design issues remain. Attempt single-prompt generation after structured drafting fails and preserve a working draft when generation is unavailable. Render primary assessment timing from the structured schedule. The run management page shows stage errors, fallback actions and outcomes for the current account and reserves an entry for reinforcement learning experiments.

## 2026-12-09 · 概念草案评分与测量日程

概念草案保留阶段评分，完整提案总分标为不适用。按组、单元和相对日校验测量时段，并定向返修已定位的排程冲突。研究规格可收敛到可估计的主问题，原始题目保留为研究目标。

## 2026-12-09 · Concept scoring and assessment calendars

Keep intermediate assessments for concept drafts and mark the full proposal score as not applicable. Validate measurement slots by group, block and relative day and repair identified calendar conflicts locally. Keep the original topic as the broader aim while allowing the formal question to match the estimand.

## 2026-12-09 · 分阶段设计与补丁校验

起草前检查缺失的主设计和测量日程，保留更好的缺口版本。章节补丁允许补齐空的主设计字段，字段出错时保存校验路径并定向重试一次。段落引用计入引文检查，直接比较证据未知时标明证据有限。

## 2026-12-09 · Staged design and patch validation

Check for missing primary design and assessment schedules before drafting and keep the better gap candidate. Allow patches to fill a missing primary design and retry invalid fields once with recorded validation paths. Recognize passage citations and flag uncertain direct evidence.

## 2026-12-09 · 分阶段提案与章节修订

自主研究任务新增可回放的证据索引、缺口评审及假设和设计核验。章节修订使用版本化补丁，仅超长时从已修复的候选稿压缩。按阶段选取证据并记录用量。新任务可用 `RESEARCH_STAGED_PROPOSAL=false` 运行旧流程进行同快照对照。

## 2026-12-09 · Staged proposals and section revisions

Autonomous jobs record replayable evidence indexes, gap reviews, and hypothesis and study-design checks. Versioned section patches preserve successful edits, and length-only failures trigger compression of the repaired draft. Record stage-specific context and usage. Set `RESEARCH_STAGED_PROPOSAL=false` on new jobs for same-snapshot comparisons against the earlier workflow.

## 2026-12-09 · 结构化输出端点识别

补齐九个 OpenAI 模型的严格 Schema 标记。识别千问区域按量付费端点，并校验官方端点使用 Chat Completions 对应的基础路径。其他端点按已验证的模型配置启用。

## 2026-12-09 · Structured output endpoint selection

Enable strict Schema for nine supported OpenAI models. Recognize documented Qwen regional pay-as-you-go endpoints and check official endpoints for the Chat Completions base path. Other endpoints require an explicit model setting.

## 2026-12-09 · 千问官方端点与研究规格重试

识别千问 AI 平台按量付费端点，以严格 Schema 请求研究规格。响应格式无效时复用已读证据定向重试一次。服务端拒绝 Schema 时，本次重试使用 JSON 模式并继续本地校验。

## 2026-12-09 · Qwen endpoint recognition and specification retry

Recognize the Qwen AI Platform pay-as-you-go endpoint for strict JSON Schema requests. Retry invalid specification responses once with the same evidence. If the provider rejects the schema, retry in JSON mode and validate the response locally.

## 2026-12-08 · 主研究设计、修订与证据覆盖

起草前核对主比较、分配排程、测量时点和确认性分析。复核前按正文长度与新增设计问题筛选修订稿。结果页展示证据覆盖，并标记证据有限的草稿评分。

## 2026-12-08 · Primary study design, revisions, and evidence coverage

The agent checks the primary comparison, allocation schedule, endpoint timing, and confirmatory analysis before writing. Revised drafts are screened for length and new design defects before model review. The result page shows evidence coverage and labels scores for evidence-limited drafts.

## 2026-12-08 · 规划结构化输出与恢复

JSON 规划统一验证 `ActionDecision`，按实际端点选择严格 Schema 或普通 JSON。结构错误最多定向重试一次，仍失败时保留已读证据并标记检索未完成。

## 2026-12-08 · Structured planning and recovery

The JSON planner validates a shared `ActionDecision` contract and selects strict Schema or JSON mode by endpoint. A malformed plan gets one targeted retry. If it fails again, the draft retains evidence already read and exposes the incomplete search.

## 2026-12-08 · 交叉排程与修订验收

自主流程在起草前检查交叉试验的区块、干预分组和保持测量时间，记录每轮发现与选用版本，连续两轮未确认有进展时停止修订。规划响应回传服务器的工具执行 ID 时，会丢弃该 ID 并继续验证动作。

## 2026-12-08 · Crossover schedules and revision review

The autonomous workflow checks crossover blocks, arms, and assessment timing before drafting. It records per-round findings and the selected revision, and stops after two consecutive attempts without verified progress. The planner discards echoed server execution IDs and continues validating the action.

## 2026-12-08 · 修订恢复与效应量核验

修订响应的结构校验失败时记录字段路径，并允许一次定向重试。摘要中的效应量须有已读正文或表格支撑才能通过交付检查。主设计匹配接受同一比较和结局的合理改写。

## 2026-12-08 · Revision recovery and effect verification

Revision schema errors record field paths and allow one targeted retry. Numerical effects require verification against read full-text results or tables before delivery is marked ready. Primary-design checks accept equivalent wording for the comparison and outcome.

## 2026-12-08 · 英文正文上限与研究设计复核

英文提案正文上限提升至 2,500 词。非劣效比较会记录效应方向并检查区间判定，效应量需明确对应指标。缺项评分显示为「评分不完整」，导出保留一份参考文献。

## 2026-12-08 · English proposal limit and design review

Raised the English proposal body limit to 2,500 words. Noninferiority review uses the direction of the contrast, and reported effect sizes require named outcomes. Incomplete rubric responses have no total, and exports preserve a single bibliography.

## 2026-12-08 — 复核结论由有效缺陷推导

初审和复核保留经校验的缺陷及未解决条件。后端根据有效缺陷判断是否还需修订，旧模型返回的矛盾布尔值不再导致复核被丢弃。

## 2026-12-08 — Review decisions derived from validated findings

Initial and follow-up reviews retain validated defects and unresolved requirements. The backend derives whether revision is needed, so a contradictory legacy flag no longer discards the review.

## 2026-12-08 — 自主模式模型调用额度

移除自主模式独立的 10 次文本模型调用上限，完整流程可继续完成审阅、证据核验和评分。任务级总调用兜底和检索循环防护继续生效。

## 2026-12-08 — 自主规划与多轮修订

提高自主规划和修订的最高轮数。检索没有新结果时提前结束，修订通过复核或重复已有稿件时停止。

## 2026-12-08 — Autonomous planning and revision rounds

Raised the planning and tool ceilings and allowed multiple revision rounds. Planning stops without new results, and revision stops after a clean review or a repeated draft.

## 2026-12-08 — Autonomous model call budget

Removed the autonomous text-only cap of ten calls so a full run can proceed through review, evidence checks, and scoring. The job-wide call guard and retrieval loop protections still apply.

## 2026-12-08 — 自主提案篇幅与主要设计校验

自主模式在生成、修订和交付时检查正文篇幅，过长或包含内部说明的提案会进入一次修订。记录主要比较、主要结局和测量时间，并在结果页显示实测篇幅。

## 2026-12-08 — Autonomous proposal length and primary design

Autonomous reports are measured before review and at delivery. Oversized drafts and reader-facing internal notes trigger one revision. Primary comparison, outcome, and applicable assessment timing are recorded, and the result page shows the measured body length.

## 2026-12-08 — 研究提案质量复盘与交付

新增方法判定检查、关键数字证据核验优先级和审阅状态。结果页与 Markdown 导出共用作者—年份引用，旧稿从保存的证据恢复绑定。加入盲评校准入口与编程反馈案例的近邻文献对照。

## 2026-12-08 — Proposal quality and delivery

Review now prioritizes method decisions and evidence for quantitative claims. Report pages and Markdown exports share author–year citations, including bindings recovered from saved evidence. Added a blind scoring runner and a near-neighbor evidence comparison for the programming feedback case.

## 2026-12-08 — 自主审阅结构化输出与研究结果页

初审和修订复核使用同一个审阅 Schema，兼容通过本地校验的单对象数组。研究结果页提前展示交付状态，以单栏或双栏排版组织正文，长篇提案按标题分段，证据编号可通过索引查看。

## 2026-12-08 — Structured autonomous reviews and research result layout

Initial review and revision verification share the review schema and accept single-object arrays that pass local validation. The result page shows delivery status first, uses a responsive layout, formats proposal headings, and provides an index for evidence identifiers.

## 2026-12-08 · 研究规格与提案生成使用严格 Schema

向已配置支持的模型发送实际的 `json_schema` 和 `strict: true`，覆盖研究规格、提案和修订稿。响应仍通过本地 Pydantic 校验。单元素数组只在内部对象通过完整校验时解包，调用记录保留原始顶层类型和恢复方式。

## 2026-12-08 · Strict schemas for research specifications and proposals

The client now sends `json_schema` with `strict: true` to configured models for research specifications, proposals, and revisions. Local Pydantic validation still applies. A single-object array is unwrapped only when the object passes validation. Call records retain the original JSON type and normalization.

## 2026-12-07 · 自主规划响应格式恢复

结构化自主规划可以还原单项数组包裹的决策对象，并将结构明确的操作数组恢复为待执行决策。还原后的动作继续经过格式、参数和访问权限校验。确认收到的规划响应无法解析或验证时，任务停止后续规划，使用已读证据继续写作，并在结果记录原因。

## 2026-12-07 · Autonomous planning response recovery

Structured planning can recover a decision wrapped in a single-item array or a clearly structured array of proposed actions. Recovered actions still undergo schema, argument, and access checks. If a confirmed planning response cannot be decoded or validated, the task stops planning, continues writing with the evidence already read, and records the reason in the result.

## 2026-12-07 · 自主研究首轮检索预算修复

自主任务的 Embedding 调用上限可通过 `RESEARCH_AGENT_EMBEDDING_CALL_BUDGET` 配置，默认 8 次。默认的 100 篇候选在无缓存时可完成 1 次查询嵌入和 5 批候选嵌入，并为可选补查保留 2 次调用。额度耗尽时，初始检索使用已取得的向量和关键词匹配继续，补查保留原证据，结果记录限制。交互式任务默认关闭 Token 上限，调用次数上限仍生效。

## 2026-12-07 · Autonomous cold retrieval budget fix

The autonomous embedding call limit is configurable via `RESEARCH_AGENT_EMBEDDING_CALL_BUDGET` and defaults to eight. A cold pool of 100 candidates can complete one query embedding and five candidate batches, with two calls available for optional expansion. When calls run out, initial retrieval continues with available vectors and keyword matching, and optional expansion retains existing evidence. The result records the retrieval limitation. Interactive jobs default to disabled token caps. Call-count limits still apply.

## 2026-12-07 · D8 方案 A 固定证据验收

六项关键回归和十题固定证据对照全部通过。冻结包保存已验证的源码、配置模板、证据和文件校验和。回放覆盖错引、强否定、修订复验、统计判据、证据缺口和续读。Docker 备份恢复通过，8 项 PostgreSQL 集成用例全部通过。详见 [D8 验收报告](backend/baselines/20261207-p0/D8-progress.md)。

## 2026-12-07 · D8 Scheme A fixed-evidence verification

All six critical regressions and ten fixed-evidence cases passed. The snapshot preserves the tested source, configuration templates, evidence, and checksums. Replays cover incorrect attribution, categorical negatives, revision verification, statistical decisions, evidence gaps, and read continuation. The Docker backup restore and all eight PostgreSQL integration tests passed. See the [D8 verification report](backend/baselines/20261207-p0/D8-progress.md).

## 2026-12-07 · D7 历史任务与交付状态兼容

结果 API 兼容旧交付字段和缺失评分。历史结果缺少交付判断时保留空状态。失败或取消任务的结果链接可查看已保存的草稿和检查点。完整结果与部分产物使用同一交付状态面板。

已核对 251 份历史结果可读。前端构建、交付状态渲染检查及结果 API 回归通过。详见 [D7 验收记录](backend/baselines/20261207-p0/D7-progress.md)。

## 2026-12-07 · D7 Saved task and delivery status compatibility

The result API reads legacy delivery fields and supports results without a score. A missing historical delivery judgment remains empty. Saved links for failed or cancelled tasks can open stored drafts and checkpoints. Completed results and partial artifacts share the same delivery status panel.

Verified that 251 historical results remain readable. The frontend build, delivery panel rendering checks, and result API regressions passed. See the [D7 verification record](backend/baselines/20261207-p0/D7-progress.md).

## 2026-12-07 · D2–D6 固定证据回放与交付复验

| 阶段 | 更新 |
| --- | --- |
| D2 · 固定证据回放 | 用 10 个固定证据案例回放检索准入、材料读取和交付校验。覆盖年份错引、摘要缺证、复验误判和分页截断。 |
| D3–D4 · 声明审计 | 普通和自主路线保存声明账本，关联最终稿位置、冻结快照、来源版本和证据引文。自主路线只用实际读到的材料审计，年份缺证、强否定缺证和直接反证会影响交付状态。 |
| D5 · 补检索与续读 | 根据研究方向和缺口判断补查是否充分。续读游标绑定任务、工具和证据池。待续读、单项超限和上下文省略的材料均可在结果中追查。 |
| D6 · 修订复验与交付 | 复核最终稿及更新后的研究规格，校验区间宽度、非劣效判据和资源假设。结果 API 与结果页提供可交付、有限交付、需要修订三种状态。页面显示阻塞性缺陷和证据限制。最终稿声明审计优先于自动评分，评分预算耗尽时保留提案和交付状态。 |

从当前源码构建的 Docker 测试镜像通过隔离备份恢复，恢复出 10 个任务、5 个运行结果、156 篇论文和 4 份全文文档。Linux 后端运行 109 项，107 项通过（含全部 8 项 PostgreSQL 集成用例），2 项为旧判定入口的预期失败。前端生产构建通过。

[D2 回放记录](backend/baselines/20261207-p0/D2-progress.md) · [D6 验收记录](backend/baselines/20261207-p0/D6-progress.md)

## 2026-12-07 · D2–D6 Fixed-evidence replay and delivery verification

| Stage | Changes |
| --- | --- |
| D2 · Fixed-evidence replay | Ten fixed-evidence cases replay retrieval admission, evidence reads, and delivery checks. They cover incorrect years, missing support in abstracts, reviewer errors, and truncated reads. |
| D3–D4 · Claim auditing | Both workflows store a claim ledger with final-draft offsets, the frozen snapshot, source versions, and exact quotes. The autonomous workflow audits evidence it actually read. Unsupported years, unsupported categorical negatives, and direct contradictions affect delivery. |
| D5 · Follow-up retrieval and continuation | Coverage checks use research direction and the evidence gap. Continuation cursors are tied to the job, tool, and evidence pool. Results track unread material, oversized items, and evidence omitted from context. |
| D6 · Revision verification and delivery | Recheck the final draft and updated research specification, including interval widths, noninferiority rules, and resource assumptions. The result API and page expose ready, limited, and needs-revision states. The page explains blocking defects and evidence limitations. Final-draft claim auditing takes priority over scoring, so the proposal and delivery state remain available if the scoring budget runs out. |

The Docker test image built from the current checkout restored the backup into an isolated database. It recovered 10 jobs, five runs, 156 papers, and four full-text documents. The Linux backend suite ran 109 tests. It passed 107, including all eight PostgreSQL integration tests, and recorded two expected failures at a legacy delivery entry point. The production frontend build passed.

[D2 replay record](backend/baselines/20261207-p0/D2-progress.md) · [D6 verification record](backend/baselines/20261207-p0/D6-progress.md)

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
