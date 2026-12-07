# 本地结构化 PDF 与证据选择

## 已实现的默认路径

PDF 的获取仍只针对入选论文前三篇。新版使用本地 pdfplumber 0.11.11 做版面恢复，
Tesseract 英文 OCR 补充嵌入图片中的文字；不调用云端视觉模型、不自动下载视觉大模型。
这是本地 CPU 可运行的实现，保留 pypdf 的文本降级路径。没有引入重型 Docling 运行时。

输出包括页面规范文本、章节路径、段落、表格、图注、图片 OCR、位置框和来源编号。
重复边缘文字和页码被排除；两栏阅读顺序使用版面启发式恢复。
跨页段落按章节、句尾和下一页开头恢复；独立表格、图片和图注不拼入正文段落。
同章节的小段落可合并，长段落在句子或单词边界拆开；表格按完整行组切分并携带列名。
引用记录包含多个 page/start/end/bbox/element_id 来源片段，存储时再次校验。
这里的偏移指向特定解析版本的规范页面文本，不是 PDF 二进制字节或印刷期刊页码。

图内 OCR 只表示转录，不保证箭头关系、数字或因果解释正确。自动论断核验不会把
figure_ocr 片段直接标为已支持。复杂合并单元格、表格推断和多栏恢复仍需要审阅。
无法可靠恢复的表格会保留普通文字并报告警告，而不会假装得到可靠行列。

## 选择规则与成本

原始查询加四组固定证据需求（文献定位、缺口、方法、评估）形成版本固定的查询。
查询、段落和摘要向量按模型配置与精确文本缓存。先做相对相关性筛选，再迭代选择：

    0.65 × relevance + 0.25 × nonredundancy + 0.10 × new facet coverage

新颖性相对于已有摘要和已选正文计算。参考文献、独立图注不参与竞争；重复概述降权，
每篇最多一个背景片段，语义重复的片段不重复选入。
存在通过相关性检查的方法正文时，第二个表格片段不能先于方法解释挤占名额。
每篇最后一个名额优先补足尚未覆盖的方法正文，前提是候选已通过相关性筛选且预算足够。
方法/局限/结果章节可通过阶段相关性补充进入候选，避免原始宽泛查询漏掉具体细节。
门槛与权重是未人工校准的启发式，不表示相关概率，也不是严格的熵减少型信息增益。

默认最多 6 个片段、单篇最多 4 个；正文合计上限 10800 字符，允许不足，不为凑数添加证据。
新正文与四组需求的 embedding 计入既有任务预算。短片段可携带章节名称参与向量计算。
未配置专用 reranker 时，真实状态为 embedding+MMR，不会声称已运行 CrossEncoder。
解析最多 40 页/240000 字符，最多处理 8 张图，图片裁剪 150 DPI；解析子进程最多 120 秒，
Linux 限制 1.5 GiB 内存和 100 秒 CPU。扫描整页 OCR 不包含在此版；当前是图片区域英文 OCR。

## 本地函数接口

`app.document_tools` 提供三个可被工作流或工具调度层调用的异步函数：

- parse_document(paper_version_id)：从数据库编号取文献，解析或读缓存。
- parse_visual(document_id, element_id, interpret=False)：返回图表转录和本地裁剪；默认不解释。
- retrieve_evidence(snapshot_id, stage, token_budget, owner=...)：读取所属用户的冻结证据，按阶段排序后在预算内返回。

函数接受数据库编号，不接受 agent 任意指定的文件路径。它们是应用内部接口，不是新增公开 HTTP 路由；
现有固定生成流程不需要模型自由调用解析工具。预算以 UTF-8 字节做保守准入估计，真实费用仍以提供商 usage 为准。

也可通过 `python -m app.document_tools parse --paper-version UUID`、
`python -m app.document_tools visual --document UUID --element p9-figure-1` 使用本地命令入口。
视觉解释必须额外传入 `--interpret`，默认只读取 OCR 与生成裁剪。

## 可选专用 reranker

默认镜像不安装 PyTorch/CrossEncoder。若要启用，在项目根目录构建：

    docker compose -f compose.local.yaml -p research-local build --build-arg INSTALL_LOCAL_RERANKER=true api worker migrate

将预下载模型目录放入 fulltext_files 持久卷的 models 子目录，设置 backend/.env：

    RESEARCH_FULLTEXT_RERANKER_PATH=/srv/research/fulltext_files/models/my-reranker
    RESEARCH_FULLTEXT_RERANKER_REVISION=1

支持可在 CPU 用标准 CrossEncoder 加载的本地模型；禁止远程自定义代码与隐式联网下载。
替换模型权重必须更新 revision。超时、依赖缺失或不兼容时回退并记录状态。
Sigmoid 分数只用于排序，不应直接解释为校准后的相关概率。

## 可选本地视觉解释

backend/.env 可设置：

    RESEARCH_VISUAL_BASE_URL=http://host.docker.internal:11434/v1
    RESEARCH_VISUAL_MODEL=your-local-vision-model

只有显式调用 parse_visual(..., interpret=True) 才会发请求。端点仅允许指定的本机/本地服务名，
服务必须支持 OpenAI-compatible 图片消息。解释与 OCR 分开保存，标记为未验证推断；
不会混入逐字引用。图像指纹、端点和模型名参与缓存键。替换同名模型后应清除相关解释缓存。
该可选链路尚未用用户部署的视觉模型做实际验收。

## 版本与已有结果

解析版本、分块版本、OCR 开关、选择版本、上下文预算及 reranker revision 参与版本缓存。
升级会创建新解析/排序版本，复用原 PDF 文件；旧检索快照和失败任务检查点不改写。
原始 PDF、裁剪图和解释缓存在 fulltext_files 卷；数据库保存结构、证据与出处。
备份应覆盖数据库和持久卷。旧阶段二冻结输入不会自动追加新正文。

## 离线验证

`python -m app.evidence_eval --input cases.json --output comparison.json` 不调用模型，比较相同字符预算和
相同每篇片段上限下的旧分块 cosine、新分块 cosine、新分块联合选择；另保留原始 top2 作为历史参照。
cases 中每组包含 candidates/vectors/query_vector/baseline_vectors/stage_vectors。
可选 old_grades/structured_grades 提供人工 0–3 级标注；没有标注时不报告 Precision/Recall。

`app.evidence_audit` 可对所属用户的旧快照生成对照数据。默认只检查；显式 --live-embeddings 才请求
embedding，最多 20 次/200000 token，只处理首篇有 PDF 的论文，不运行生成或评估。
它保存 embedding-checkpoints.json。该审计工具不是研究任务恢复入口；失败后先检查已有检查点，
不要盲目重跑未知结果的请求。自动生成的章节覆盖和向量重复度只是代理指标，不替代人工相关性判断。

本次真实 PDF 验证样例可用于定位回归，但不能据此声称整个学术领域的检索精度已经提升。
