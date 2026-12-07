# 持久化文献库与可复现检索

默认网页任务现在使用 PostgreSQL 长期文献库。外部来源只扩充候选，不再按来源配额直接选最终五篇。公开文献元数据可复用，查询、候选池入口和排序快照按任务用户隔离。

## 用户行为

- **复用已保存文献**：同题、相同 embedding 配置和 Top K 读取同一不可变快照，不访问外部来源、不重新计算查询或候选向量。更换生成或评审模型不会改变该快照。
- **查找更新文献**：从当前库及外部来源构建新候选版本，成功排序后才更新同题入口；旧快照、旧任务保持可读。
- **使用指定文献版本**：填结果页面展示的 `rag-...` 版本编号，可固定同一证据和顺序。只能读取自己有权限的版本，也兼容自己已有任务的历史快照。
- 更换 embedding 模型会在已保存的同一候选池中生成另一份排序版本，允许结果次序或 Top K 改变。不同模型、端点、显式 embedding_revision 和维度不会混算；仅修改默认模型不等于修改旧版本。
- 批量实验主动刷新时，整个批次的同题条件共享一个新候选池，不会每次重复都重新检索。固定输入的离线 A–D 不走实时库检索。

默认路径关闭模型依赖的运行中补查，避免后续生成改变固定的文献集合。待核验声明仍保留并展示；需要补充材料时主动建立新检索版本。旧的无数据库/本地实验兼容路径保留。

## 存储与检索

复用原 `papers/paper_versions/paper_sources/retrieval_snapshots`。新增 `rag_documents`、当前文献版本入口、embedding 配置与向量缓存、文献向量关联、不可变候选池及排序表。迁移会把数据库已有论文版本加入检索库，不调用模型。摘要与出处依然按原数据保留，缺摘要的论文存库但不会作为正文证据入选。

查询先通过带 GIN 索引的英文全文检索和已有向量召回候选。当前实现使用确定性的 cosine 精确重排和版本 ID 同分排序；尚未引入 Cross-Encoder 或 HNSW。向量缓存按精确输入文本哈希与配置分开，最多每批 20 条，只调用缺失内容；后续聚类等步骤也复用同一文本的已存向量。查询首次构建可能仍需外部 API 和 embedding，命中快照后直接读取。

当前 pgvector 用于库内精确向量搜索，未安装扩展时可使用 SQL 数组精确距离兼容路径。生产需按语料规模测 p95、Recall@K 后再添加按配置及维度隔离的 HNSW 索引，不承诺任意规模下的延迟。高维模型可保存及精确比较，HNSW 的 vector/halfvec 维度限制需要另选方案。

当前相关性准入是**可解释的初始规则，不是已校准的概率**：摘要可用、主题词覆盖，网络安全查询额外检查领域词；元数据论文、明显跨领域或主题词不足的候选会保留在库和排序诊断里，但不进入主证据集。无通用 cosine 硬阈值。校准后可在对应 embedding 目录项设置 `min_retrieval_similarity`；这个值参与排序配置指纹。词汇规则可能漏掉同义表达，特别是未覆盖领域和非英文文献，需要后续标注集与重排器迭代。

找到的达标文献不足 K 时返回实际数量并显示提示，不凑满数量。该有限结果仍固定保存，主动刷新可更新；完全没有可用证据则明确失败，不保存 Local fallback 充当真实论文。

## 配置

无需修改现有密钥；默认已启用。可把 `backend/.env.rag.sample` 中的配置合并到 `.env`：

~~~dotenv
RESEARCH_RAG_ENABLED=true
RESEARCH_RAG_CANDIDATES=100
RESEARCH_RAG_PER_SOURCE=20
RESEARCH_RAG_REVISION=rag-v1
~~~

候选数控制入池上限，不是每次选入正文的数量。arXiv 当前仍遵循客户端限流与数量边界。明确修改检索策略时增加 `RESEARCH_RAG_REVISION`，保留旧结果供回放。

## 部署和维护

Compose 数据库镜像保持 PostgreSQL 17，加入固定版本 pgvector。首次初始化自动启用扩展；已有数据库先备份，再由管理员执行一次：

~~~powershell
docker compose -f compose.local.yaml -p research-local up -d db
docker compose -f compose.local.yaml -p research-local exec db psql -U postgres -d research -c "CREATE EXTENSION IF NOT EXISTS vector;"
docker compose -f compose.local.yaml -p research-local up -d --build
~~~

使用原数据库卷；无需清库或导出重建原任务。模型向量按需补齐，不会自动对全部历史论文收费。管理命令：

~~~powershell
docker compose -f compose.local.yaml -p research-local exec api python -m app.rag_admin status
docker compose -f compose.local.yaml -p research-local exec api python -m app.rag_admin embed --model qwen3.7-text-embedding --limit 100
~~~

第二条默认只检查缺失数量。加 `--live` 才生成向量，会产生 embedding 费用；适合在空闲时分批补全库内向量。模型配置和维度变化时使用新的 embedding_revision，保留旧向量。首次在已有数组数据上启用扩展时，应在维护窗口回填新 vector 列再建立索引。

历史本地 JSON 可以只读挂载后导入论文元数据（不导入提案或重新生成）：

~~~powershell
docker compose -f compose.local.yaml -p research-local run --rm --no-deps -v "$($PWD.Path)/backend/data:/legacy:ro" api python -m app.rag_admin import --directory /legacy
~~~

## 离线相关性评估

准备 JSON 数组，每项包含 `query`、按顺序排列的 `retrieved` 文献 ID 列表、`grades`（ID 到 0–3 人工相关性等级的映射）。只有 2/3 级算二元相关；所有返回 ID 都必须有标注，避免把未标注资料当成不相关。命令：

~~~powershell
python -m app.rag_admin evaluate --input judgments.json --k 5
~~~

输出 Precision@K、Recall@K、分级 nDCG@K 和填满率。Recall 的范围是被标注的候选池，不是全网。模型、语言、预处理、候选集合及标注集分别版本化，不能照搬其他模型的 cosine 阈值。

## 一致性与保护

同题首次构建采用数据库会话锁，远程调用期间不持有长事务；候选和结果在成功后发布。API 调用嵌入任务的分层检查点，重启读取已保存结果，未知付费调用不自动重试。数据库不可用时不会悄悄退回文件检索破坏一致性。所有实验比较仍需固定快照，并明确是否在测试 embedding 排序本身。
