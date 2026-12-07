# 阶段 1 预发部署与验收

建议先在一台 Linux 主机上跑 Docker Compose。预发和生产各用自己的域名、数据库卷、模型密钥与 Compose 项目。首发使用一个 worker，文献以元数据和摘要为主。

## 需要手动填写的配置

普通研究和批量实验页面提供生成模型、embedding 模型、评审模型、temperature 和正文语言选项。侧栏的界面语言选择会保存在浏览器中。正文选“跟随题目语言”时，中文题目使用中文正文，英文题目使用英文正文。

后端通过 `RESEARCH_CHAT_MODELS` 指定聊天模型目录。例如 `'[{"id":"gpt-4o-mini","temperature_min":0,"temperature_max":2},{"id":"gpt-4o","temperature_min":0,"temperature_max":2}]'`。通过 `RESEARCH_EMBEDDING_MODELS=text-embedding-3-small,text-embedding-3-large` 指定向量模型。列表须包含当前默认模型，模型需在同一 API 端点和密钥下可访问。仅将已确认支持聊天 JSON 模式的模型加入聊天列表。若模型不接受 temperature，可加 `"supports_temperature":false`，前端禁用该输入，后端省略此参数。

生成温度按任务保存，工作流评审温度固定为 0.3（供应商不支持此参数时省略）。更换模型后生成质量和 Token 使用量可能变化，先用小批次核对结果。

中文题目检索英文文献源前会生成英文查询，保留专业术语和缩写。首次转换计入模型预算，后续任务可复用同题、同转换模型和端点的缓存。运行记录保存原始题目、实际检索词和本次模型配置。翻译失败时任务报告 `query_translation_failed`。冻结快照的实验继续使用原快照。

从仓库根目录把 `deploy/.env.example` 复制为 `deploy/.env`。这个文件由 Git 忽略，备份时限制读取权限。

| 配置 | 填法 |
| --- | --- |
| `RESEARCH_DOMAIN` | 填预发域名，例如 `research-staging.example.com`。让 DNS 指向主机，允许外部访问 TCP 80 和 443。Caddy 会为可公开验证的域名申请 HTTPS 证书。 |
| `RESEARCH_USERNAME`、`RESEARCH_PASSWORD_HASH` | 填一个预发邀请账号。运行 `docker run --rm -it caddy:2 caddy hash-password` 交互输入密码，把输出的 bcrypt 哈希放在单引号内。 |
| `POSTGRES_ADMIN_PASSWORD`、`POSTGRES_APP_PASSWORD`、`RESEARCH_PROXY_TOKEN` | 分别使用三个独立随机值。应用密码使用十六进制字符，便于安全放进数据库连接串。 |
| `LLM_API_KEY`、`LLM_BASE_URL`、`LLM_MODEL`、`EMBEDDING_MODEL` | 按预发模型供应商填写。确认同一个端点和密钥可以访问聊天和 embedding 模型，聊天模型支持 JSON 模式和 `max_tokens`。使用独立密钥，并在供应商侧设置消费上限。 |
| `SEMANTIC_SCHOLAR_API_KEY` | 可选。首次预发可留空。 |
| `RESEARCH_JOB_*` | 先按示例运行基准题，参考实际 Token 和 p95 耗时再收紧。默认每题最多 100 次模型调用、20 分钟，每次最多生成 4096 Token。任务预算在调用前使用输入估算，在调用后按供应商返回的用量记账。 |

可以在本机生成三个随机值。

~~~powershell
python -c "import secrets; [print(secrets.token_hex(32)) for _ in range(3)]"
~~~

账号认证由 Caddy 处理，后端根据受信任的用户标识检查任务归属。Compose 只公开网关端口。默认示例配置一个邀请账号。需要多位用户时，为每位用户配置独立的 `basic_auth` 条目，否则共享账号也会共享任务访问权限。 [Caddy 账号配置](https://caddyserver.com/docs/caddyfile/directives/basic_auth) · [自动 HTTPS](https://caddyserver.com/docs/automatic-https)

## 启动预发

在仓库根目录执行。生产使用另一个 Compose 项目名和环境文件。

~~~powershell
docker compose --env-file deploy/.env -p research-staging config --quiet
docker compose --env-file deploy/.env -p research-staging up -d --build
docker compose --env-file deploy/.env -p research-staging ps -a
docker compose --env-file deploy/.env -p research-staging logs --tail 100 migrate api worker gateway
~~~

`migrate` 应以状态码 0 结束，数据库和 API 应为 healthy。通过 HTTPS 登录后提交题目，确认状态从排队到运行再到结果。容器部署下旧的同步运行、实验和训练端点仅保留在本地模式，线上网关只代理任务接口。

## 导入旧数据

先决定允许迁移到预发的文件范围。用已审查的副本作为只读输入，可排除未跟踪的私人运行文件。导入器保留旧路径、内容校验值和新 ID；字段缺失导致无法规范化的记录仍可作为原始归档。损坏的 JSON 会报告为错误。重复导入同一份数据会跳过已处理文件。

以下命令在 Windows PowerShell 中挂载当前项目的 `backend/data`。在 Bash 中可把 `$($PWD.Path)` 改成 `$PWD`。

~~~powershell
docker compose --env-file deploy/.env -p research-staging run --rm --no-deps -v "$($PWD.Path)/backend/data:/legacy:ro" migrate python -m app.import_legacy --data-dir /legacy --check
docker compose --env-file deploy/.env -p research-staging run --rm --no-deps -v "$($PWD.Path)/backend/data:/legacy:ro" migrate python -m app.import_legacy --data-dir /legacy
~~~

先核对导入计数，再重复执行第二条命令检查 `already_imported`。历史数据中缺失的快照引用保留在原始 JSON，数据库关联为空。

## 多供应商模型配置（本地 Docker）

完整模板见 `backend/.env.sample`，模型目录见 `backend/model_catalog.json`。真实密钥只填写在忽略提交的 `backend/.env` 中。已有 `.env` 时合并所需字段，保留当前密钥和其他设置；不要用空白模板覆盖原文件。

1. 在 `.env` 设置 `MODEL_CATALOG_FILE=model_catalog.json`。启用后，旧的 `RESEARCH_CHAT_MODELS` / `RESEARCH_EMBEDDING_MODELS` 列表不再控制页面。
2. 填写需要使用的供应商地址、密钥。生成、评审、embedding 各自按模型的 provider 寻找连接，可以混搭供应商。Qwen 与其 embedding 默认共用 Qwen 连接。
3. 在 JSON 中找到相应条目，将 `api_model` 改为供应商实际提供的模型名称，并将 `enabled` 改成 `true`。`id` 是页面和任务保存的标识，通常保留不变；`label` 可以自行修改。密钥不要写入 JSON。
4. 如需修改默认选择，设置下面三个变量，值对应 JSON 的 `id`。也可在普通页面与实验端逐次选择。

~~~dotenv
RESEARCH_DEFAULT_GENERATION_MODEL=qwen4-max
RESEARCH_DEFAULT_REVIEWER_MODEL=gpt-6.2-sol
RESEARCH_DEFAULT_EMBEDDING_MODEL=qwen3.7-text-embedding
~~~

| 供应商 | `.env` 中填写 | JSON 中修改 |
| --- | --- | --- |
| OpenAI | `OPENAI_PROVIDER_API_KEY`；地址通常为 `https://api.openai.com/v1` | 已添加 GPT-4、GPT-5、GPT-6 系列文本模型；按账号权限使用 |
| Qwen | `QWEN_PROVIDER_API_KEY` 与 `QWEN_PROVIDER_BASE_URL`；密钥和地址区域应一致 | 已启用 `qwen4-max`、`qwen3.8-max`、`qwen3.7-max`、`qwen3.7-plus`、`qwen3.8-flash`、`qwen3.7-flash` |
| DeepSeek | `DEEPSEEK_PROVIDER_API_KEY`，默认地址 `https://api.deepseek.com/v1` | `deepseek-chat` 中核对 `api_model`，`enabled=true` |
| Kimi | `KIMI_PROVIDER_API_KEY` 与平台对应的 `KIMI_PROVIDER_BASE_URL` | `kimi-chat` 的 `api_model` 改为实际模型名，`enabled=true` |
| Qwen embedding | 使用上述 Qwen 连接 | `qwen3.7-text-embedding` 已启用，可与其他供应商生成模型自由组合 |
| 本地生成 | `LOCAL_PROVIDER_BASE_URL`，服务有认证时填写 `LOCAL_PROVIDER_API_KEY` | `local-chat` 的 `api_model` 改为服务公开的模型名，`enabled=true` |
| 本地 embedding | `LOCAL_EMBEDDING_BASE_URL`，有认证时填写 `LOCAL_EMBEDDING_API_KEY` | `local-embedding` 的 `api_model` 改为服务公开的模型名，`enabled=true` |

OpenAI 仍兼容现有 `LLM_API_KEY` / `LLM_BASE_URL`。若填写了新的 `OPENAI_PROVIDER_*`，新值优先。其他供应商不会借用 OpenAI 密钥。页面显示“已配置”只代表本地字段完整，模型访问权限、余额和服务可用性仍需实际运行确认。

Qwen embedding 的配置示例：

~~~dotenv
MODEL_CATALOG_FILE=model_catalog.json
QWEN_PROVIDER_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_PROVIDER_API_KEY=填写阿里云百炼密钥
RESEARCH_DEFAULT_EMBEDDING_MODEL=qwen3.7-text-embedding
~~~

~~~json
{
  "id": "qwen3.7-text-embedding",
  "provider": "qwen",
  "api_model": "qwen3.7-text-embedding",
  "kind": "embedding",
  "enabled": true
}
~~~

本地量化模型需要先由 Ollama、vLLM、llama.cpp 等服务加载，再提供兼容 OpenAI 的接口；本应用填写服务公开的模型名，不填写 GGUF 文件路径。Docker 里的应用连接 Windows 主机时使用 `host.docker.internal`，例如生成服务 `http://host.docker.internal:8001/v1`，embedding 服务 `http://host.docker.internal:8002/v1`；Ollama 通常为 `http://host.docker.internal:11434/v1`。服务需要监听容器可访问的地址。无认证的本地服务密钥留空即可。生成与 embedding 可以共用同一个地址，但该服务必须分别支持 `/chat/completions` 和 `/embeddings`。

模型目录中的 `supports_temperature=false` 表示请求不发送 temperature，页面会禁用温度输入；GPT-5/6 的预设采用保守配置，使用推理预算 `low` 和 `max_completion_tokens`。如果某个模型的文档明确支持温度，可自行调整该条目。`supports_json_mode=false` 用于不接受 `response_format` 参数的本地兼容服务；即便关闭该参数，模型仍须按提示返回有效 JSON。Qwen、DeepSeek 占位的 `request_options.extra_body` 用于关闭思考模式，若所选具体模型不支持这些字段，请按该模型文档移除或调整。

修改 `.env` 或 JSON 后，在项目根目录运行，重新构建会把 JSON 复制进镜像：

~~~powershell
docker compose -f compose.local.yaml -p research-local up -d --build
~~~

等待服务启动后刷新 `http://localhost:8080/#experiment`。未启用、模型名未填写或连接缺失的占位会标记“未配置”，无法提交。切换 embedding 后新任务会重新生成向量；不要把不同模型的向量直接混用。云部署使用 `deploy/.env` 给 `compose.yaml` 注入同名环境变量；密钥填写在部署主机，JSON 仍需随镜像构建。

模型核对来源（2026-11-21）：[OpenAI 模型目录](https://developers.openai.com/api/docs/models)、[GPT-6.2 参数说明](https://developers.openai.com/api/docs/guides/latest-model)、[阿里云 embedding API](https://help.aliyun.com/en/model-studio/text-embedding-synchronous-api)。当前密钥的只读模型目录返回了 GPT-5、GPT-5.4、GPT-5.5、GPT-5.6、GPT-6、GPT-6.1、GPT-6.2 等名称；本项目仅加入适合当前文本接口的选项。列出模型不等于已通过付费生成验证。

## 真实模型质量验收

在含原始 Git 提交 `e55ce1b` 的仓库中，从 `backend` 运行。先验证冻结的 10 份快照，再用预发密钥显式启动付费测试。选择同一供应商可访问的评审模型。四组使用相同文献顺序、生成配置和预算，评审只读题目、最终稿和该题统一的源摘要。冲突题是受控合成样例，需与九道历史题分开解读。

~~~powershell
python -m app.benchmark
python -m app.benchmark --live --review-model YOUR_REVIEW_MODEL --output ./phase1-benchmark
~~~

逐题结果和 `summary.json` 会记录有效配对数、平均配对分差及 85+ 比例。人工复核任务覆盖、证据冲突及未核实声明，尤其关注方向性补查和修订回退是否改善最终稿。默认验证命令不访问模型。

线上任务的文献数设置用于首轮检索。若终稿有未核实的关键声明，且本题尚未补查，可补入最多两篇有摘要的文献，总数仍限十篇。已有论文编号保持不变。冻结快照的对照实验关闭补查，以便保持各组的文献输入一致。

## 备份、故障演练与发布

先在预发演练同题并发、重复提交、取消和 worker 重启。已保存的步骤在租约过期后可恢复。遇到可能已计费但无确认结果的模型调用时，任务会结束并报告原因。供应商 429 同样会报告，便于按供应商的配额处理。

备份用 `pg_dump -Fc`，先在容器内写文件，再复制到受限目录，避免 PowerShell 直接重定向二进制。下列恢复命令只用于新建的演练数据库。

~~~powershell
docker compose --env-file deploy/.env -p research-staging exec db pg_dump -U postgres -Fc -f /tmp/research.dump research
docker compose --env-file deploy/.env -p research-staging cp db:/tmp/research.dump ./research.dump
docker compose --env-file deploy/.env -p research-staging exec db createdb -U postgres -O research_app research_restore_test
docker compose --env-file deploy/.env -p research-staging exec db pg_restore -U postgres --role=research_app --no-owner --exit-on-error -d research_restore_test /tmp/research.dump
~~~

保留预发验证过的应用镜像与 Git 提交。先用独立数据库副本验证新版迁移及上一版应用的兼容性，再切生产。切回时使用上一个已验证的镜像版本，保留数据库卷。首轮放量前确认恢复库中可读取任务、运行和证据关联，并记录失败率、费用和 p95。 [PostgreSQL 备份](https://www.postgresql.org/docs/current/app-pgdump.html) · [Docker Compose 文件复制](https://docs.docker.com/reference/cli/docker/compose/cp/)
