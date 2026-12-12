import { Activity, AlertTriangle, FlaskConical, RefreshCw } from "lucide-react";
import { useEffect, useState } from "react";
import { readManagementJobs, readManagementLog } from "./api";
import { useLanguage } from "./i18n";
import type { ManagementJob, ManagementLog } from "./types";

const issueReasons = new Map<string, [string, string]>([
  ["no_literature_available", ["当前没有可读取的文献来源。", "No readable literature sources were available."]],
  ["no_new_evidence", ["本轮检索没有新增可用证据。", "The latest search produced no new usable evidence."]],
  ["no_useful_action", ["规划器未能给出可继续执行的检索动作。", "The planner returned no actionable retrieval step."]],
  ["read_incomplete", ["部分已请求的证据片段尚未读完。", "Some requested evidence passages remained unread."]],
  ["planning_limit", ["已达到规划轮数上限。", "The planning round limit was reached."]],
  ["tool_budget_exhausted", ["已达到检索工具调用上限。", "The retrieval tool budget was exhausted."]],
  ["tool_budget_reserved_for_reading", ["剩余工具调用优先用于读取已找到的证据。", "Remaining tool calls were reserved for reading located evidence."]],
  ["budget_reserved_for_delivery", ["规划停止，剩余模型预算留给后续交付。", "Planning stopped to reserve the remaining model budget for delivery."]],
  ["model_refusal", ["模型拒绝返回该阶段的结果。", "The model declined to return a result for this stage."]],
  ["response_schema_rejected", ["模型服务拒绝了请求中的结构定义。", "The model provider rejected the requested response schema."]],
  ["external_expansion_blocked", ["外部文献扩展未启用，或已达到单轮上限。", "External literature expansion is disabled or its one-round limit was reached."]],
  ["expected_top_level_json_object", ["模型返回的 JSON 顶层不是对象。", "The model returned a JSON value other than an object."]],
  ["response_schema_mismatch", ["模型返回的字段不符合响应结构要求。", "The model response fields did not match the required schema."]],
  ["invalid_stage_output", ["阶段输出未通过校验。", "The stage output failed validation."]],
  ["evaluation_incomplete", ["评分结果缺少必需的评分项。", "The evaluation omitted required criteria."]],
  ["model_budget_exhausted", ["任务已达到模型调用预算。", "The run reached its model budget."]],
  ["embedding_budget_exhausted", ["向量嵌入调用已达到预算。", "The embedding budget was exhausted."]],
  ["RateLimitError", ["模型服务触发限流。", "The model provider rate-limited the request."]],
  ["provider_rate_limited", ["模型服务触发限流。", "The model provider rate-limited the request."]],
  ["APITimeoutError", ["模型服务未在规定时间内响应。", "The model provider did not respond in time."]],
  ["APIConnectionError", ["无法连接模型服务。", "The connection to the model provider failed."]],
  ["job_timeout", ["任务超过运行时限。", "The run exceeded its time limit."]],
  ["design_unresolved", ["研究设计仍有未解决的检查项。", "Research design checks remain unresolved."]],
  ["candidate_validation_failed", ["候选修订稿未通过校验。", "The revised draft failed validation."]],
  ["structured_generation_unavailable", ["结构化生成未能交付可用稿件。", "Structured generation did not produce a usable draft."]],
  ["claim_audit_unavailable", ["本轮未能完成论断证据审查。", "The evidence audit for claims did not complete."]],
  ["fallback_delivery", ["任务触发了降级交付。", "The run used fallback delivery."]],
  ["needs_revision", ["交付检查发现提案仍需修订。", "Delivery checks found that the proposal needs revision."]],
  ["limited", ["交付结果存在质量或证据限制。", "Delivery has quality or evidence limitations."]],
  ["proposal_exceeds_body_limit", ["提案正文超过长度上限。", "The proposal exceeds the body length limit."]],
  ["primary_design_missing", ["提案缺少主要研究设计。", "The proposal is missing its primary study design."]],
  ["claims_need_verification", ["部分研究论断仍需证据核实。", "Some research claims still require verification."]],
  ["claims_contradicted", ["检索证据与部分研究论断不一致。", "Retrieved evidence contradicts some research claims."]],
]);

const recoveryActions = new Map<string, [string, string]>([
  ["continue_with_available_evidence", ["使用已有证据继续", "Continue with available evidence"]],
  ["preserve_available_output", ["保留已有产物", "Preserve available output"]],
  ["generate_provisional_proposal", ["生成暂定提案", "Generate a provisional proposal"]],
  ["retain_previous_proposal", ["保留上一版提案", "Retain the previous proposal"]],
  ["continue_to_scoring", ["继续评分", "Continue to scoring"]],
  ["single_prompt_proposal", ["尝试单提示词生成提案", "Try single-prompt proposal generation"]],
  ["single_prompt", ["使用单提示词生成", "Use single-prompt generation"]],
  ["design_template", ["依据已有材料整理工作稿", "Assemble a working draft from saved material"]],
]);

const eventImpacts = new Map<string, [string, string]>([
  ["evidence_limited", ["后续结论受现有证据覆盖范围限制。", "Later findings are limited by the available evidence."]],
  ["unavailable", ["本阶段没有可用结果。", "This stage produced no usable result."]],
  ["degraded", ["进入降级交付流程。", "The run switched to fallback delivery."]],
  ["attempted", ["启动了降级尝试。", "A fallback was attempted."]],
  ["rejected", ["候选修订未被采用。", "The candidate revision was rejected."]],
  ["generated", ["已生成降级稿。", "A fallback draft was generated."]],
  ["generation_unavailable", ["模型生成未完成，保存已有材料。", "Model generation did not complete. Saved material was preserved."]],
]);

export function ManagementPage() {
  const zh = useLanguage() === "zh";
  const label = (cn: string, en: string) => zh ? cn : en;
  const [jobs, setJobs] = useState<ManagementJob[] | null>(null);
  const [selected, setSelected] = useState("");
  const [log, setLog] = useState<ManagementLog | null>(null);
  const [listError, setListError] = useState(false);
  const [logError, setLogError] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const status = (value: string) => ({
    queued: label("排队中", "Queued"), running: label("运行中", "Running"),
    succeeded: label("已保存", "Saved"), failed: label("失败", "Failed"),
    cancelled: label("已取消", "Cancelled")
  }[value] ?? value);
  const date = (value: string) => new Date(value).toLocaleString(zh ? "zh-CN" : "en");

  useEffect(() => {
    const controller = new AbortController();
    setListError(false);
    void readManagementJobs(controller.signal).then(({ jobs: rows }) => {
      if (controller.signal.aborted) return;
      setJobs(rows);
      setSelected((old) => rows.some((job) => job.id === old) ? old : rows[0]?.id ?? "");
    }).catch(() => { if (!controller.signal.aborted) setListError(true); });
    return () => controller.abort();
  }, [refresh]);

  useEffect(() => {
    const controller = new AbortController();
    setLogError(false);
    if (!selected) return () => controller.abort();
    void readManagementLog(selected, controller.signal).then((value) => {
      if (!controller.signal.aborted) setLog(value);
    }).catch(() => { if (!controller.signal.aborted) setLogError(true); });
    return () => controller.abort();
  }, [selected, refresh]);

  const activeLog = log?.id === selected ? log : null;
  const exceptions = activeLog?.events.filter((event) => event.severity !== "info") ?? [];
  const normalEvents = activeLog?.events.filter((event) => event.severity === "info") ?? [];

  function renderEvent(event: ManagementLog["events"][number]) {
    const reason = issueReasons.get(event.code);
    const isException = event.severity !== "info";
    const action = event.action && recoveryActions.get(event.action);
    const impact = event.outcome && eventImpacts.get(event.outcome);
    return (
      <li key={event.sequence} className={`management-event management-${event.severity}`}>
        <div>
          {isException && <AlertTriangle size={16} aria-hidden="true" />}
          <strong>{event.severity === "error" ? label("错误", "Error") : event.severity === "warning"
            ? label("警告", "Warning") : label("正常", "Info")}</strong>
          <code>{event.stage}</code>
        </div>
        {isException && <p className="management-reason">
          <strong>{label("原因", "Reason")}</strong>{" "}
          {reason ? label(...reason) : label("日志记录了下方诊断码，未提供可显示的具体说明。",
            "The log recorded the diagnostic code below without a displayable explanation.")}
        </p>}
        {event.model_reason && <p className="management-reason">
          <strong>{label("模型诊断", "Model diagnosis")}</strong>{" "}{event.model_reason}
        </p>}
        <div>
          <code>{event.code}</code>
          {event.response_json_type && <span>{label("JSON 返回类型", "Returned JSON type")} <code>{event.response_json_type}</code></span>}
        </div>
        {(event.action || event.outcome) && <div>
          {event.action && <span>{label("措施", "Action")} {action ? label(...action) : <code>{event.action}</code>}</span>}
          {event.outcome && <span>{label("影响", "Impact")} {impact ? label(...impact) : <code>{event.outcome}</code>}</span>}
        </div>}
        {event.fields?.length ? <ul className="management-findings">
          {event.fields.map((field) => {
            const explanation = issueReasons.get(field);
            return <li key={field}>{explanation ? label(...explanation) : <code>{field}</code>}</li>;
          })}
        </ul> : null}
        <small>{[
          event.provider, event.model, event.http_status && `HTTP ${event.http_status}`,
          event.total_tokens != null && `${event.total_tokens.toLocaleString()} tokens`,
          event.occurred_at && date(event.occurred_at)
        ].filter(Boolean).join(" · ")}</small>
      </li>
    );
  }
  return (
    <div className="management-page">
      <section className="input-panel">
        <div className="management-heading">
          <h2><Activity aria-hidden="true" />{label("运行管理", "Run management")}</h2>
          <button type="button" onClick={() => setRefresh((value) => value + 1)}>
            <RefreshCw aria-hidden="true" />{label("刷新", "Refresh")}
          </button>
        </div>
        {listError && <p role="alert">{label("无法读取任务列表。", "Unable to load runs.")}</p>}
        {!jobs && !listError && <p role="status">{label("正在读取任务…", "Loading runs…")}</p>}
        {jobs?.length === 0 && <p>{label("当前账户暂无研究任务。", "No research runs for this account yet.")}</p>}
        {Boolean(jobs?.length) && (
          <label>
            {label("最近的研究任务", "Recent research runs")}
            <select value={selected} onChange={(event) => setSelected(event.target.value)}>
              {jobs?.map((job) => <option key={job.id} value={job.id}>
                {status(job.status)} · {date(job.created_at)} · {job.topic}
              </option>)}
            </select>
          </label>
        )}
      </section>

      {selected && <section className="input-panel">
        <div className="management-heading">
          <h3>{label("阶段日志", "Stage log")}</h3>
          <span>{label("异常", "Exceptions")} ({exceptions.length})</span>
        </div>
        <a href={`#result=${selected}`}>{label("查看用户结果", "Open research result")}</a>
        <p className="management-job-id"><code>{selected}</code></p>
        {logError && <p role="alert">{label("无法读取阶段日志。", "Unable to load the stage log.")}</p>}
        {!activeLog && !logError && <p role="status">{label("正在读取日志…", "Loading log…")}</p>}
        {activeLog && exceptions.length === 0 && <p>{activeLog.events.length
          ? label("没有记录到异常。", "No exceptions recorded.")
          : label("当前尚无阶段记录。", "No stages recorded yet.")}</p>}
        {exceptions.length > 0 && <ol className="management-events">{exceptions.map(renderEvent)}</ol>}
        {normalEvents.length > 0 && <details key={selected} className="management-normal-events">
          <summary>{label("正常日志", "Normal logs")} ({normalEvents.length})</summary>
          <ol className="management-events">{normalEvents.map(renderEvent)}</ol>
        </details>}
      </section>}

      <section className="input-panel">
        <div className="management-heading">
          <h3><FlaskConical aria-hidden="true" />{label("强化学习实验", "Reinforcement learning experiments")}</h3>
          <span>{label("规划中", "Planned")}</span>
        </div>
        <p>{label("预留给后续的策略对比、奖励函数和实验回放。",
          "Reserved for policy comparisons, reward functions and experiment replays.")}</p>
      </section>
    </div>
  );
}
