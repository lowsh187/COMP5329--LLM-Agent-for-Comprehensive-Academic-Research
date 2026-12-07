# 2026-12-07 · D1 基线核查

按单人综合排期提前一天开始 D1。继续使用 `reliability-upgrade` 工作树，基准提交为 `2cb5a35ad0cea60c59259e2499a926540a249f89`。开工时有 34 条已跟踪修改、79 条未跟踪记录。自主 Agent、文档检索和证据工具包含尚未提交的实现，以本次归档为复现输入。

## 冻结结果

- `baseline-inputs.zip` 包含 284 个输入，其中有 128 份检索快照和 5 个 Skill 文件。归档含前后端源码、依赖清单、数据库结构、提示词、rubric、工具、试验配置、Compose 配置和原 P0 十题索引。逐项核对了 ZIP 内容及 SHA-256。清单见 `baseline-manifest.json`。
- 归档排除了真实环境文件、运行缓存和数据库备份。11 月 23 日的 dump、两份 PDF 和一张图的哈希复核通过。原恢复记录为 10 个 jobs、5 个 runs、156 篇 papers、4 条 fulltext documents。这些计数属于历史恢复。
- 后端直接运行时，`token_limits_enabled=false`，RAG 和全文开关为 true。直接运行的模型配置为 `gpt-4o-mini` 和 `text-embedding-3-small`。源码裸默认启用 Token 上限，生产 Compose 默认关闭，本地 Compose 从 `backend/.env` 读取。容器的生效值待查。
- Phase 2 的生成和评审配置为 `qwen4-max`，向量配置为 `qwen3.7-text-embedding`。模型名均为配置标识，本次无新增响应标识。GPU 探测为 RTX 5060 Laptop，8151 MiB 显存，驱动 592.15。

## 验证与阻塞

| 项目 | 结果 |
|---|---|
| 前端生产构建 | `npm run build --prefix frontend` 通过。 |
| Git diff 空白检查 | 通过。 |
| 后端同步测试 | 12 项通过，4 项依赖 PostgreSQL 的用例跳过。 |
| 后端完整测试 | 当前环境 Windows asyncio 在创建内部 socketpair 时阻塞。默认事件循环与 Selector 均复现。异步测试待重跑。 |
| Phase 2 无付费预检 | 直接调用检查分支通过，核对 8 个固定快照、A–D 四组和 2 次重复，共规划 64 次。普通 CLI 在进入 Windows asyncio 时阻塞。预检未发出模型请求。 |
| Compose 静态配置 | 本地和使用占位值的生产配置均解析出 db、migrate、api、worker、gateway。 |
| Docker 与数据库 | 已尝试通过 Desktop 程序和 CLI 启动。Linux engine 管道仍缺失，CLI 读取安装注册表失败，WSL 返回 `E_ACCESSDENIED`。容器健康检查、隔离恢复和真实任务链待验证。 |

## 后续工单

D2 补齐十题各自的预期行为、证据范围、夹具和六项关键回归。当前十题索引包含风险描述和部分 fixture 指针。Docker 恢复后，再补容器生效值、隔离恢复和旧结果读取。P1 首项为最小声明账本与普通路线适配，随后接入自主路线核验。
