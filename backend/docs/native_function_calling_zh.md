# 原生工具调用

普通页面勾选自主研究后，可选择三种工具协议：

- auto：仅当当前模型和服务端配置通过能力验证时使用原生，否则沿用 JSON 动作协议。
- native：明确要求原生 Function Calling，不支持则报错，不在请求失败后自动切换。
- json：始终使用原有结构化动作协议。

两种路径共用 ResearchTools 网关、owner/资源检查、返回预算、循环限制和任务预算。
原生路径通过 Chat Completions 的 tools/tool_calls/role=tool/tool_call_id 传递请求与结果。
默认禁用并行调用，每轮最多一个工具；规划仍最多三轮。研究规格、草稿、审查和评分继续使用结构化 JSON。

工具调用消息无普通文本 content 是合法情况。参数、工具名称及 finish_reason 均在本地校验。
模型请求消息在工具执行前写入付费检查点，工具结果也保存；重放复用原调用 ID 和结果。
协议选择保存在任务检查点中，后续能力登记变化不会改变已有任务的执行路径。

前端 agent_execution 显示实际协议、是否有已验证配置、是否观察到原生调用及每次调用编号。
这只验证通信协议，不保证研究结论正确，也不会开放外部搜索、任意代码或云端视觉权限。

## 能力测试

在已完成迁移的本地服务中：

    docker compose -f compose.local.yaml -p research-local exec api python -m app.tool_probe --model qwen4-max

默认只检查，不请求模型。增加 --live 后最多两次小请求，每次最多 256 输出 token：

    docker compose -f compose.local.yaml -p research-local exec api python -m app.tool_probe --model qwen4-max --live

测试只调用无副作用的 echo_marker，再发送工具结果验证后续消息，不运行研究任务。
总预算 5000 token、最多两次提供商请求。记录保存在 native_tool_probes，结果未知时不自动重发。
成功后登记 native_tool_capabilities，auto 模式便可使用原生协议。未通过验证不登记成功。
验证按模型目录配置、实际提供商端点和 API model 指纹区分；配置变化后需要重新验证。

目前生产路径默认使用普通工具 schema 和后端 Pydantic 校验。strict schema 转换有离线测试，
没有把未验收提供商的 strict/结构化输出组合默认开启。JSON 模式与原生模式均保留兼容性测试。


自主模式现已支持受限的 `expand_literature`，先查本地数据库，再按需调用现有论文来源。冻结或实验任务禁用。具体权限、预算和恢复规则见 [自主外部补检索](autonomous_external_retrieval_zh.md)。


原生兼容性：仍请求 `parallel_tool_calls=false`，但兼容提供商一次返回 1–4 个工具调用。后端先检查整批参数、已有证据编号、调用 ID 唯一性及剩余次数，再逐个执行，每个结果保留对应的 `tool_call_id`。依赖新检索结果的动作放在下一轮。超过四个、重复 ID、非法工具/参数或越权编号仍拒绝；中途恢复复用已完成的调用和结果，不重发已记录的付费规划请求。

## JSON 规划

- `tool_protocol=json` 使用统一的 `ActionDecision` 结构。支持严格 JSON Schema 的官方 Chat Completions 路线会发送受约束的响应格式，工具权限和业务参数仍由服务端校验。
- 当前 DeepSeek Chat 路线使用普通 JSON。DeepSeek Responses 的 Schema 和 Beta 工具参数的 `strict` 属于不同接口能力。
- 自定义兼容网关使用普通 JSON。用该端点验证规划 Schema 后，可在对应模型的 `backend/model_catalog.json` 条目设置 `"json_schema_on_custom_endpoint": true`。官方平台的模型支持列表不能验证自定义网关。
- 调用记录的 `response_format_type` 显示实际发送的格式。规划格式错误最多重试一次。端点明确拒绝严格 Schema 时，当前任务后续规划也使用普通 JSON 设置。
