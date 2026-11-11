# 阶段 1 预发部署与验收

建议先在一台 Linux 主机上跑 Docker Compose。预发和生产各用自己的域名、数据库卷、模型密钥与 Compose 项目。首发使用一个 worker，文献以元数据和摘要为主。

## 需要手动填写的配置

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

## 真实模型质量验收

在有仓库快照文件的环境中，从 `backend` 运行。先验证冻结的 10 份快照，再用预发密钥显式启动付费测试。选择同一供应商可访问的评审模型，评审只读题目、最终稿和证据摘录。两组使用相同文献顺序、生成配置和预算。

~~~powershell
python -m app.benchmark
python -m app.benchmark --live --review-model YOUR_REVIEW_MODEL --output ./phase1-benchmark
~~~

逐题结果和 `summary.json` 会记录有效配对数、平均配对分差及 85+ 比例。人工复核任务覆盖、证据冲突及未核实声明，尤其关注方向性补查和修订回退是否改善最终稿。默认验证命令不访问模型。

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
