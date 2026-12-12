import {
  AlertCircle,
  BarChart3,
  BookOpen,
  BrainCircuit,
  ClipboardList,
  FileText,
  FlaskConical,
  Lightbulb,
  Loader2,
  Play,
  Search,
  Sparkles
} from "lucide-react";
import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { JobRequestError, cancelResearchJob, readResearchArtifacts, readResearchJob, readResearchResult, runExperiment, runResearch, submitResearchJob } from "./api";
import { hasProposalBibliography, proposalMarkdown, readerProposal, referenceLine, reportCitationRenderer, sourceHref } from "./reportReferences";
import { ManagementPage } from "./ManagementPage";
import { BatchExperiment } from "./BatchExperiment";
import { ModelSettingsFields } from "./ModelSettingsFields";
import { t, useLanguage, setLanguage } from "./i18n";
import type { AgentExecution, DeliveryStatus, ModelSettings, PartialResearchResult } from "./types";
import type {
  Evaluation,
  ExperimentCondition,
  ExperimentResult,
  IndependentExperimentCondition,
  Paper,
  ResearchJob,
  ResearchResult,
  RunMetrics
} from "./types";

const sampleTopics = [
  "LLM-based feedback generation for programming education",
  "Retrieval augmented generation for academic literature review",
  "AI-assisted research question generation in higher education"
];

const independentConditions: IndependentExperimentCondition[] = [
  "baseline_with_retrieval",
  "multi_stage_with_retrieval",
  "multi_stage_without_retrieval",
  "multi_stage_group_selection"
];

export function App() {
  const language = useLanguage();
  useEffect(() => { document.documentElement.lang = language === "zh" ? "zh-CN" : "en"; }, [language]);
  const [route, setRoute] = useState(() => window.location.hash.slice(1));
  const [demoMode, setDemoMode] = useState(import.meta.env.VITE_RESEARCH_DEPLOYED !== "true");
  const page = route === "management" ? "management" : route.startsWith("experiment") ? "experiment" : "single";
  const resultId = route.startsWith("result=") ? route.slice(7) : null;
  const batchId = route.startsWith("experiment=") ? route.slice(11) : null;
  useEffect(() => {
    const update = () => setRoute(window.location.hash.slice(1));
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);

  return (
    <main className="app">
      <section className="layout">
        <aside className="sidebar">
          <label>{t("Language / 语言")}<select value={language} onChange={(event) => setLanguage(event.target.value as "zh" | "en")}>
              <option value="en">{t("English")}</option><option value="zh">{t("中文")}</option>
            </select>
          </label>
          <div className="product-title">
            <Sparkles aria-hidden="true" />
            <div>
              <h1>{t("Academic Research Agent")}</h1>
              <p>{t("Experiment workspace")}</p>
            </div>
          </div>

          <div className="nav-switch">
            <button className={page === "single" ? "active" : ""} type="button" onClick={() => { window.location.hash = ""; }}>
              {t("Single Run")}</button>
            <button
              className={page === "experiment" ? "active" : ""}
              type="button"
              onClick={() => { window.location.hash = "experiment"; }}
            >
              {t("Batch Experiments")}</button>
            <button className={page === "management" ? "active" : ""} type="button"
              onClick={() => { window.location.hash = "management"; }}>
              {language === "zh" ? "运行管理" : "Run management"}
            </button>
          </div>

          {page === "single" && !resultId ? <label className="check-row">
            <input type="checkbox" checked={demoMode} onChange={(event) => setDemoMode(event.target.checked)} />
            {t("Use demo data while backend is unavailable")}</label> : null}
        </aside>

        <section className="content">
          {page === "management" ? <ManagementPage /> : page === "experiment" ? <BatchExperiment batchId={batchId} /> : resultId ? (
            <SavedResearchResult key={resultId} jobId={resultId} />
          ) : <SingleRunPage demoMode={demoMode} />}
        </section>
      </section>
    </main>
  );
}

function SavedResearchResult({ jobId }: { jobId: string }) {
  const [saved, setSaved] = useState<ResearchResult | PartialResearchResult | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setSaved(null);

    async function load() {
      try {
        const result = await readResearchResult(jobId, controller.signal);
        if (!controller.signal.aborted) setSaved(result);
      } catch (err) {
        if (controller.signal.aborted) return;
        if (!(err instanceof JobRequestError) || err.status !== 409) throw err;
        const artifacts = await readResearchArtifacts(jobId, controller.signal);
        if (controller.signal.aborted) return;
        if (artifacts.status === "running" || artifacts.status === "queued") {
          setError("Research task in progress");
        } else {
          setSaved(artifacts);
        }
      }
    }

    void load().catch((err) => {
      if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Unable to load result");
    });
    return () => controller.abort();
  }, [jobId, retry]);
  if (error) return <div role="alert"><p>{t(error)}</p><button onClick={() => setRetry((value) => value + 1)}>{t("Try again")}</button></div>;
  if (!saved) return <LoadingState label="Loading saved result" />;
  return "artifacts" in saved
    ? <PartialResultView result={saved} showFailure />
    : <ResearchResultView result={saved} demoMode={false} />;
}

function SingleRunPage({ demoMode }: { demoMode: boolean }) {
  const [modelSettings, setModelSettings] = useState<ModelSettings>({});
  const [settingsReady, setSettingsReady] = useState(false);
  const [topic, setTopic] = useState(sampleTopics[0]);
  const [maxPapers, setMaxPapers] = useState(5);
  const [autonomous, setAutonomous] = useState(false);
  const [allowExpansion, setAllowExpansion] = useState(true);
  const [toolProtocol,setToolProtocol] = useState<"auto" | "native" | "json">("auto");
  const [condition, setCondition] = useState<ExperimentCondition>("multi_stage_with_retrieval");
  const [result, setResult] = useState<ResearchResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [job, setJob] = useState<ResearchJob | null>(null);
  const [partial, setPartial] = useState<PartialResearchResult | null>(null);
  const [jobId, setJobId] = useState(() => sessionStorage.getItem("research-job"));
  const [monitorVersion, setMonitorVersion] = useState(0);
  const submission = useRef<{ payload: string; key: string } | null>(null);
  const frozenEvidence = modelSettings.retrieval_mode === "frozen" || Boolean(modelSettings.retrieval_snapshot_id);
  const pending = !demoMode && Boolean(jobId) && (!job || job.status === "queued" || job.status === "running");

  useEffect(() => {
    if (demoMode || !jobId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll(id: string) {
      try {
        const next = await readResearchJob(id, controller.signal);
        if (controller.signal.aborted) return;
        if (next.status === "succeeded") {
          const output = await readResearchResult(id, controller.signal);
          if (controller.signal.aborted) return;
          setResult(output);
        } else if (next.status === "failed") {
          setError(jobError(next.error));
          const saved = await readResearchArtifacts(id, controller.signal);
          if (controller.signal.aborted) return;
          setPartial(saved);
        } else if (next.status === "cancelled") {
          const saved = await readResearchArtifacts(id, controller.signal);
          if (controller.signal.aborted) return;
          setPartial(saved);
        } else if (next.status === "queued" || next.status === "running") {
          timer = setTimeout(() => void poll(id), 2000);
        }
        setJob(next);
      } catch (err) {
        if (!controller.signal.aborted) {
          setError(err instanceof Error ? err.message : "Unable to check the research task");
          if (err instanceof JobRequestError && err.status === 404) {
            sessionStorage.removeItem("research-job");
            setJobId(null);
            setJob(null);
          }
        }
      }
    }
    void poll(jobId);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [demoMode, jobId, monitorVersion]);

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setPartial(null);
    setError("");
    setLoading(true);

    try {
      const request = { topic: topic.trim(), max_papers: maxPapers, condition, ...modelSettings,tool_protocol:toolProtocol,
        allow_external_expansion: allowExpansion && !frozenEvidence,
        execution_mode: autonomous && !demoMode && condition === "multi_stage_with_retrieval"
          ? "autonomous" as const : "workflow" as const };
      if (!demoMode) {
        const payload = JSON.stringify(request);
        if (!submission.current || submission.current.payload !== payload) {
          submission.current = { payload, key: crypto.randomUUID() };
        }
        const next = await submitResearchJob(request, submission.current.key);
        submission.current = null;
        if (next) {
          sessionStorage.setItem("research-job", next.id);
          setResult(null);
          setPartial(null);
          setJob(next);
          setJobId(next.id);
          return;
        }
      }
      const data = await runResearch(request, demoMode);
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Unknown frontend integration error");
    } finally {
      setLoading(false);
    }
  }

  async function handleCancel() {
    if (!jobId) return;
    try {
      const next = await cancelResearchJob(jobId);
      setJob(next);
      if (next.status === "cancelled") {
        setPartial(await readResearchArtifacts(jobId));
        sessionStorage.removeItem("research-job");
        setJobId(null);
        setError("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to cancel the task");
    }
  }

  return (
    <div className="page-stack">
      <form className="input-panel run-form" onSubmit={handleSubmit}>
        <label htmlFor="topic">{t("Research topic")}</label>
        <textarea
          id="topic"
          rows={4}
          value={topic}
          onChange={(event) => setTopic(event.target.value)}
          placeholder={t("Enter a research topic")}
        />

        <div className="form-grid">
          <div className="select-row">
            <label htmlFor="max-papers">{t("Papers")}</label>
            <input
              id="max-papers"
              type="number"
              min={1}
              max={10}
              value={maxPapers}
              onChange={(event) => setMaxPapers(Number(event.target.value))}
            />
          </div>

          <div className="select-row">
            <label htmlFor="condition">{t("Condition")}</label>
            <select
              id="condition"
              value={condition}
              onChange={(event) => setCondition(event.target.value as ExperimentCondition)}
            >
              {independentConditions.map((item) => (
                <option key={item} value={item}>
                  {t(conditionLabel(item))}
                </option>
              ))}
            </select>
          </div>
        </div>

        {!demoMode ? <label>
          <input type="checkbox" checked={autonomous && condition === "multi_stage_with_retrieval"}
            disabled={loading || pending || condition !== "multi_stage_with_retrieval"}
            onChange={(event) => setAutonomous(event.target.checked)} />
          {t("Autonomous research")}
        </label> : null}
        {autonomous && condition === "multi_stage_with_retrieval" && !demoMode ? <p>
          {t("Choose evidence, fill specific literature gaps when allowed, review the proposal, and revise once when needed.")}
        </p> : null}
        {autonomous && condition === "multi_stage_with_retrieval" && !demoMode ? <p>
          {t("You can state the intended method and any fixed measurement timing in the topic.")}
        </p> : null}
        {autonomous && !demoMode ? <label>
          <input type="checkbox" checked={allowExpansion && !frozenEvidence} disabled={loading || pending || frozenEvidence}
            onChange={e => setAllowExpansion(e.target.checked)} />
          {t("Allow one literature expansion (local database first)")}
          {frozenEvidence ? <small>{t("Frozen evidence disables literature expansion.")}</small> : null}
        </label> : null}
        {autonomous && !demoMode ? <label>{t("Tool protocol")}
          <select value={toolProtocol} disabled={loading || pending} onChange={e=>setToolProtocol(e.target.value as typeof toolProtocol)}>
            <option value="auto">{t("Auto: verified native or JSON")}</option>
            <option value="native">{t("Native function calling")}</option>
            <option value="json">{t("Structured JSON actions")}</option>
          </select>
        </label> : null}
        {!demoMode ? <ModelSettingsFields value={modelSettings} onChange={setModelSettings} onReady={setSettingsReady} disabled={loading || pending} /> : null}
        <button type="submit" disabled={loading || pending || (!demoMode && !settingsReady) || topic.trim().length < 3}>
          {loading || pending ? <Loader2 className="spin" aria-hidden="true" /> : <Search aria-hidden="true" />}
          {t("Generate")}</button>
      </form>

      <div className="samples">
        {sampleTopics.map((sample) => (
          <button type="button" key={sample} onClick={() => setTopic(sample)}>
            {sample}
          </button>
        ))}
      </div>

      {error ? <ErrorMessage message={error} /> : null}
      {pending ? (
        <div className="samples">
          <span role="status">{t(job?.status === "queued" ? "Queued" : "Research task in progress")}</span>
          <button type="button" onClick={() => void handleCancel()}>{t("Cancel task")}</button>
          {error ? <button type="button" onClick={() => {
            setError("");
            setMonitorVersion((value) => value + 1);
          }}>{t("Check again")}</button> : null}
        </div>
      ) : null}
      {partial && !pending && !demoMode ? <PartialResultView result={partial} /> : null}
      {!result && !partial && !loading && !pending ? <EmptyState /> : null}
      {loading ? <LoadingState label="Generating results" /> : null}
      {result ? <ResearchResultView result={result} demoMode={demoMode} /> : null}
    </div>
  );
}

function PartialResultView({ result, showFailure = false }: { result: PartialResearchResult; showFailure?: boolean }) {
  const execution: AgentExecution | undefined = [...result.artifacts].reverse()
    .find((artifact) => artifact.stage === "artifact:agent_manifest")?.content;
  return (
    <section className="input-panel">
      <h2>{t("Saved research artifacts")}</h2>
      <p>{result.topic}</p>
      {showFailure && result.status === "failed" ? <p role="status">{t(jobError(result.error))}</p> : null}
      {showFailure && result.status === "cancelled" ? <p role="status">{t("Task cancelled")}</p> : null}
      <ResearchDeliveryPanel status={result.delivery_status} execution={execution} scored={Boolean(result.evaluation)} />
      <p>{t(result.evaluation_status === "not_applicable" ? "Concept draft · Full proposal not scored"
        : result.evaluation_status === "completed" ? "Evaluation completed"
        : result.evaluation_status === "incomplete" ? "Evaluation incomplete" : "Evaluation unavailable")}</p>
      <p>{t("Recorded model calls")} {result.llm_calls.length} · {t("Recorded tokens")} {result.total_tokens}
        {result.usage_incomplete ? ` · ${t("Usage incomplete")}` : ""}</p>
      {result.llm_calls.filter((call) => call.error_type).map((call, index) => (
        <p key={index}>
          {[call.stage, call.response_error || call.error_type, ...(call.response_validation_issues ?? [])].join(" · ")}
        </p>
      ))}
      {result.evaluation ? <EvaluationPanel evaluation={result.evaluation} execution={execution} /> : null}
      {result.artifacts.length === 0 ? <p>{t("No completed writing artifacts")}</p> : null}
      {result.artifacts.map((artifact) => (
        <details key={artifact.id} open={"proposal" in artifact.content}>
          <summary>{t(artifact.stage)}</summary>
          <pre className="saved-artifact">{JSON.stringify(artifact.content, null, 2)}</pre>
        </details>
      ))}
      {result.evidence ? <details>
        <summary>{t("Saved evidence")}</summary>
        <pre className="saved-artifact">{JSON.stringify(result.evidence, null, 2)}</pre>
      </details> : null}
    </section>
  );
}

function jobError(code: string | null | undefined): string {
  switch (code) {
    case "query_translation_failed": return "query_translation_failed";
    case "provider_rate_limited": return "The model provider is rate limiting requests. Try again later.";
    case "provider_outcome_unknown": return "The model provider did not confirm the last call. It was not automatically repeated.";
    case "model_budget_exhausted": return "This task reached its model budget.";
    case "job_timeout": return "This task reached its time limit.";
    case "model_unavailable": return "The model provider is unavailable.";
    case "agent_specification_response_invalid": return "The research specification response remained invalid after retry.";
    case "agent_specification_model_refusal": return "The model declined to generate the research specification.";
    default: return "This research task could not complete.";
  }
}

function ExperimentPage({ demoMode }: { demoMode: boolean }) {
  const [topic, setTopic] = useState("atom physics");
  const [maxPapers, setMaxPapers] = useState(5);
  const [repeats, setRepeats] = useState(1);
  const [conditions, setConditions] = useState<IndependentExperimentCondition[]>([
    "baseline_with_retrieval",
    "multi_stage_with_retrieval"
  ]);
  const [result, setResult] = useState<ExperimentResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setLoading(true);

    try {
      const data = await runExperiment(
        {
          topic: topic.trim(),
          max_papers: maxPapers,
          repeats,
          conditions
        },
        demoMode
      );
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Unknown experiment error");
    } finally {
      setLoading(false);
    }
  }

  function toggleCondition(condition: IndependentExperimentCondition) {
    setConditions((current) => {
      if (current.includes(condition)) {
        return current.length === 1 ? current : current.filter((item) => item !== condition);
      }
      return [...current, condition];
    });
  }

  return (
    <div className="page-stack">
      <form className="input-panel run-form" onSubmit={handleSubmit}>
        <label htmlFor="experiment-topic">{t("Experiment topic")}</label>
        <textarea
          id="experiment-topic"
          rows={4}
          value={topic}
          onChange={(event) => setTopic(event.target.value)}
          placeholder={t("Run one topic through selected conditions")}
        />

        <div className="form-grid">
          <div className="select-row">
            <label htmlFor="experiment-papers">{t("Papers")}</label>
            <input
              id="experiment-papers"
              type="number"
              min={1}
              max={10}
              value={maxPapers}
              onChange={(event) => setMaxPapers(Number(event.target.value))}
            />
          </div>

          <div className="select-row">
            <label htmlFor="repeats">{t("Repeated runs")}</label>
            <input
              id="repeats"
              type="number"
              min={1}
              max={5}
              value={repeats}
              onChange={(event) => setRepeats(Number(event.target.value))}
            />
          </div>
        </div>

        <div className="condition-list">
          {independentConditions.map((item) => (
            <label className="check-row condition-option" key={item}>
              <input type="checkbox" checked={conditions.includes(item)} onChange={() => toggleCondition(item)} />
              {t(conditionLabel(item))}
            </label>
          ))}
        </div>

        <button type="submit" disabled={loading || topic.trim().length < 3 || conditions.length === 0}>
          {loading ? <Loader2 className="spin" aria-hidden="true" /> : <Play aria-hidden="true" />}
          {t("Run Experiment")}</button>
      </form>

      {error ? <ErrorMessage message={error} /> : null}
      {!result && !loading ? <EmptyState /> : null}
      {loading ? <LoadingState label="Running experiment" /> : null}
      {result ? <ExperimentView result={result} /> : null}
    </div>
  );
}

const deliveryLabels = {
  ready: "Ready for delivery",
  limited: "Deliverable with limitations",
  needs_revision: "Needs revision",
} as const;

const deliveryWarningLabels: Readonly<Partial<Record<string, string>>> = {
  specification_unavailable: "Structured research design generation was unavailable.",
  structured_writing_unavailable: "Structured proposal writing was unavailable.",
  planning_provider_unavailable: "The provider interrupted literature planning. Drafting used available evidence.",
  research_question_design_mismatch: "The study design cannot answer the stated research question.",
  planning_response_invalid: "Planning stopped after an invalid model response. The draft uses evidence already read.",
  embedding_budget_exhausted: "The embedding call limit was reached. Retrieval continued with cached vectors or keyword matching.",
  requested_evidence_unread: "Some requested evidence remains unread.",
  read_evidence_omitted_from_context: "Some read evidence fell outside the review context.",
  no_read_evidence: "No usable evidence was read.",
  no_inline_paper_citations: "The proposal needs citations to its source papers.",
  invalid_review_assertion: "A reviewer assertion failed validation.",
  proposal_exceeds_body_limit: "The proposal exceeds the application body limit.",
  proposal_contains_internal_sections: "The proposal body still includes internal revision or evidence notes.",
  primary_design_missing: "The proposal has no recorded primary design.",
  structured_study_schedule_missing: "The study has no structured schedule for its assessments.",
  delayed_and_immediate_assessments_overlap: "Assessment slots overlap.",
  assessment_calendar_same_kind_overlap: "Assessment slots overlap.",
  assessment_calendar_coverage_invalid: "The assessment calendar does not match the planned assessments.",
  assessment_calendar_offset_invalid: "An assessment does not use the declared delay.",
  assessment_calendar_slot_invalid: "An assessment slot extends beyond its scheduled day.",
  assessment_calendar_anchor_invalid: "The assessment calendar needs a block-end or topic-end anchor.",
  immediate_assessment_offset_missing: "The immediate assessment has no structured offset.",
  unread_inline_chunk_citations: "Some inline evidence citations could not be matched to a read passage.",
  primary_design_not_stated: "The proposal body omits elements of its recorded primary design.",
  structured_crossover_schedule_missing: "The crossover is missing a structured allocation schedule.",
  structured_parallel_schedule_missing: "The parallel groups are missing a structured allocation schedule.",
  schedule_confirmatory_analysis_missing: "The schedule lacks a structured confirmatory analysis.",
  schedule_weeks_inconsistent: "Teaching blocks overlap or do not match the stated intervention weeks.",
  schedule_primary_arms_not_distinct: "The primary comparison repeats the same arm.",
  schedule_primary_arms_missing: "The allocation schedule omits an arm required for the primary comparison.",
  schedule_parallel_group_switches_arms: "A parallel group switches intervention arms.",
  schedule_contrast_scope_mismatch: "The confirmatory comparison does not match the allocation design.",
  primary_confirmatory_arms_mismatch: "The confirmatory analysis uses different arms from the primary comparison.",
  confirmatory_analysis_outcome_dependent: "The confirmatory analysis changes based on observed outcomes without documented error control.",
  schedule_precision_inputs_missing: "The precision or power calculation lacks documented planning inputs.",
  schedule_within_topic_contrast_missing: "Some topics lack both arms needed for the within-topic comparison.",
  schedule_arms_confounded_with_topic: "The primary arms are assigned to different topics throughout the schedule.",
  schedule_endpoint_combines_arms: "The primary measurement combines exposure to different arms.",
  schedule_retention_window_reexposed: "A topic is taught again under another arm before its retention test.",
  schedule_primary_timing_mismatch: "The primary design and schedule disagree on when retention is measured.",
  schedule_methodology_day_mismatch: "The methodology gives a different day for the primary follow-up.",
  user_schedule_timing_mismatch: "The schedule conflicts with the assessment timing stated in the topic.",
  schedule_proposal_timing_mismatch: "The proposal and schedule disagree on when retention is measured.",
  schedule_noninferiority_power_unspecified: "Noninferiority power needs an assumed true difference and a target power.",
  schedule_width_claimed_as_power: "Interval width alone does not establish power for noninferiority.",
  revision_verification_incomplete: "The final draft could not complete review or revision verification.",
  noninferiority_decision_rule_mismatch: "The noninferiority decision rule needs a prespecified margin and a matching test.",
  nonsignificance_used_as_falsification: "The design treats a non-significant result as falsification.",
  unverified_research_resource_guarantee: "Confirm access to the compute or restricted data required by the design.",
  claims_contradicted: "Retrieved evidence contradicts one or more proposal claims.",
  two_arm_precision_overstated: "The estimated precision is too high for the stated two-arm calculation.",
  hypothesis_decision_direction_conflict: "The hypothesis decision rule uses the predicted direction as falsification.",
  noninferiority_interval_conflict: "The draft confuses inconclusive intervals with evidence of inferiority.",
  ambiguous_effect_size_mapping: "Label the outcome for each reported effect size and check it against the source results.",
  primary_hypothesis_population_mismatch: "The primary analysis averages across mastery levels but the hypothesis targets a subgroup.",
  claims_need_verification: "Some key claims require verification.",
  quantitative_claims_without_body_verification: "Some attributed effect sizes could not be verified in source results.",
};

function ResearchDeliveryPanel({ status, execution, scored }: {
  status?: DeliveryStatus | null;
  execution?: AgentExecution | null;
  scored: boolean;
}) {
  if (!status && !execution) return null;
  const reportQuality = execution?.report_quality;
  const coverage = reportQuality?.evidence_coverage;
  const review = execution?.revision_verification ?? execution?.review;
  const reviewLabels = {
    verification_unavailable: "Review unavailable",
    issues_remain: "Review found unresolved issues",
    review_limited: "Review completed with limitations",
    review_passed: "Review passed",
  } as const;
  const missingBody = reportQuality?.cited_papers_without_body_evidence?.length ?? 0;
  const reviewDiagnostics = Object.entries(execution?.delivery_diagnostics ?? {})
    .filter(([stage]) => ["agent_design_structure_repair", "agent_design_timing_repair", "agent_design_repair", "agent_review", "agent_revision",
      "agent_revision_check", "agent_claim_repair"].includes(stage));
  const independence = execution?.evaluation_assessment?.independence;
  const conceptOnly = execution?.revision_stop_reason === "design_not_ready";
  const methodLabels = {scheduled_intervention: "Scheduled intervention", computational: "Computational study",
    literature_review: "Literature review", other: "Other research method"} as const;
  const scheduleLabels = {included: "Schedule specified", required: "The design needs an intervention schedule",
    not_required: "No intervention schedule required"} as const;
  const evaluationLabel = conceptOnly ? "Concept draft · Full proposal not scored"
    : !scored ? execution?.evaluation_status === "incomplete" ? "Evaluation incomplete" : "Evaluation unavailable" : independence === "same_model"
    ? "Same-model automated evaluation" : independence === "different_model"
      ? "Separate-model automated evaluation" : "Automated evaluation";
  const deliveryIssues = new Set([
    ...(reportQuality?.warnings ?? []).flatMap((code) => {
      const label = deliveryWarningLabels[code];
      return label ? [t(label)] : [];
    }),
    ...(review?.high_impact_defects ?? []),
    ...(reportQuality?.unresolved_requirements ?? []),
    ...(execution?.delivery_issues ?? []).map((code) => t(deliveryWarningLabels[code] ?? code)),
    ...(conceptOnly ? execution?.intermediate_results?.research_design?.local_findings ?? [] : [])
      .map((code) => t(deliveryWarningLabels[code] ?? code)),
  ]);

  return (
    <section className="input-panel" aria-label={t("Evidence and review status")}>
      {status ? <h3>{t(deliveryLabels[status])}</h3> : <p>{t("Delivery status was not recorded.")}</p>}
      {execution?.delivery_mode && execution.delivery_mode !== "standard" &&
        <p role="status">{t({
          provisional: "Full provisional proposal saved. Some design checks remain unresolved.",
          single_prompt: "Full proposal saved using fallback generation. Some stages were unavailable.",
          design_template: "A working draft was assembled from saved material. Some sections require development.",
        }[execution.delivery_mode])}</p>}
      <dl className="research-status-list">
        <div><dt>{t("Generation status")}</dt><dd>{t(conceptOnly ? "Concept draft" : "Draft generated")}</dd></div>
        {execution?.research_method && <div><dt>{t("Research method")}</dt>
          <dd>{t(methodLabels[execution.research_method])}</dd></div>}
        {execution?.study_schedule_status && <div><dt>{t("Intervention schedule")}</dt>
          <dd>{t(scheduleLabels[execution.study_schedule_status])}</dd></div>}
        {execution?.primary_assessment_time && <div><dt>{t("Planned primary assessment")}</dt>
          <dd>{execution.primary_assessment_time}</dd></div>}
        {execution?.review_status ? <div><dt>{t("Review status")}</dt>
          <dd>{t(reviewLabels[execution.review_status])}</dd></div> : null}
        <div><dt>{t("Evaluation source")}</dt><dd>{t(evaluationLabel)}</dd></div>
        {([
          ["research_gap", "Research gap assessment"],
          ["research_hypothesis", "Hypothesis assessment"],
          ["research_design", "Research design assessment"],
        ] as const).map(([key, label]) => {
          const score = execution?.intermediate_results?.[key]?.assessment?.score;
          return typeof score === "number" ? <div key={key}><dt>{t(label)}</dt><dd>{score}/100</dd></div> : null;
        })}
        {coverage ? <>
          {coverage.initial_snapshot_papers != null ? <div><dt>{t("Papers in initial snapshot")}</dt>
            <dd>{coverage.initial_snapshot_papers}</dd></div> : null}
          <div><dt>{t("Abstracts read for this task")}</dt><dd>{coverage.abstracts_in_context}</dd></div>
          <div><dt>{t("Body passages read for this task")}</dt><dd>{coverage.body_passages_in_context}</dd></div>
        </> : null}
        {reportQuality?.body_length ? <div>
          <dt>{t(conceptOnly ? "Concept draft length" : "Proposal body length")}</dt>
          <dd>{reportQuality.body_length.count} / {reportQuality.body_length.limit}{" "}
            {t(reportQuality.body_length.unit === "mixed_chinese" ? "Chinese characters and other words" : "words")}</dd>
        </div> : null}
      </dl>
      <p>{t(conceptOnly ? "Research concept saved. Design checks blocked full proposal generation."
        : "Generated research draft; scientific validity has not been independently verified.")}</p>
      {reportQuality?.evidence_status === "abstract_only"
        ? <p role="status">{t("Evidence is limited to abstracts; no body passages were read.")}</p> : null}
      {execution?.literature_unverified && <p role="status">
        {t("No source text was available. The research gap and novelty still need literature verification.")}
      </p>}
      {execution?.stop_reason && execution.stop_reason !== "evidence_ready"
        ? <p role="status">{t(execution.stop_reason === "no_new_evidence"
          ? "The current literature pool yielded no new evidence; sufficiency was not confirmed."
          : "Evidence collection stopped within its limits; sufficiency was not confirmed.")}</p> : null}
      {missingBody ? <p role="status">{t("Some cited papers have no verified body excerpts.")} ({missingBody})</p> : null}
      {execution?.revision_stop_reason === "no_verified_progress"
        ? <p role="status">{t("Revision stopped after two attempts without verified improvement.")}</p> : null}
      {execution?.selected_revision != null && Boolean(execution.revision_count) ? (
        <p>{t("Selected draft")} · {execution.selected_revision === 0 ? t("Initial draft") : execution.selected_revision}
          {" / "}{execution.revision_count}</p>
      ) : null}
      {reviewDiagnostics.length ? <details>
        <summary>{t("Review diagnostics")}</summary>
        <ul>{reviewDiagnostics.map(([stage, reason]) => <li key={stage}><code>{stage}</code> {reason}</li>)}</ul>
      </details> : null}
      {deliveryIssues.size ? <ul>{Array.from(deliveryIssues, (issue) => <li key={issue}>{issue}</li>)}</ul> : null}
      {scored ? <p>{t("Automated model score; it is not independent quality certification.")}</p> : null}
    </section>
  );
}

function CitationParagraph({ value, links }: { value: string; links: ReadonlyMap<string, string> }) {
  const labels = [...links.keys()].filter((label) => value.includes(label)).sort((a, b) => b.length - a.length);
  if (!labels.length) return <p className="research-copy">{value}</p>;
  const pattern = new RegExp("(" + labels.map((label) => label.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "g");
  return <p className="research-copy">{value.split(pattern).map((part, index) => {
    const id = links.get(part);
    return id ? <a key={index} href={"#evidence-" + id} onClick={() => {
      const details = document.getElementById("evidence-" + id)?.closest("details");
      if (details) details.open = true;
    }}>{part}</a> : part;
  })}</p>;
}

function ResearchProposalText({ value, links }: { value: string; links: ReadonlyMap<string, string> }) {
  return (
    <div className="research-proposal-copy">
      {value.split(/^(#{1,6})[ \t]+(.+)$/gm).map((part, index) => {
        if (index % 3 === 1) return null;
        if (index % 3 === 2) {
          const Heading = index === 2 && value.startsWith("# ") ? "h4" : "h5";
          return <Heading key={index}>{part.trim()}</Heading>;
        }
        const body = part.trim().replace(/^---[ \t]*$/gm, "").trim();
        return body ? <CitationParagraph key={index} value={body} links={links} /> : null;
      })}
    </div>
  );
}

function downloadProposal(markdown: string) {
  const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown;charset=utf-8" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "research-proposal.md";
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1_000);
}

function ResearchResultView({ result, demoMode }: { result: ResearchResult; demoMode: boolean }) {
  const stages = useMemo(() => buildStages(result), [result]);
  const citations = reportCitationRenderer(result, t("Source unavailable"));
  const proposal = citations.render(readerProposal(result.proposal));
  const proposalPapers = new Set(citations.used);
  const renderedStages = stages.map((stage) => ({ ...stage, value: citations.render(stage.value) }));
  const retrieval = result.embedding_analysis?.retrieval_database as { quality?: string } | undefined;
  const execution = result.agent_execution;

  return (
    <div className="result-stack research-result">
      <header className="result-header">
        <div>
          <p className="overline">
            {t(demoMode ? "Demo data" : "Backend integration")} | {t(conditionLabel(result.condition))}
          </p>
          <h2>{result.topic}</h2>
          {retrieval?.quality === "limited" ? <p className="research-version">
            {t("Literature retrieval has limitations.")}
          </p> : null}
        </div>
      </header>

      <ResearchDeliveryPanel status={result.delivery_status} execution={execution} scored={Boolean(result.evaluation)} />

      {stages.length ? (
        <section className="stage-grid">
          {renderedStages.map((stage) => (
            <article className={[
              "stage-card",
              stage.title === "Research Question" ? "research-question" : "",
              stage.value.length > 520 ? "research-stage-wide" : "",
            ].filter(Boolean).join(" ")} key={stage.title}>
              <div className="card-title">
                <stage.icon aria-hidden="true" />
                <h3>{t(stage.title)}</h3>
              </div>
              <CitationParagraph value={stage.value} links={citations.links} />
            </article>
          ))}
        </section>
      ) : null}

      <section className="stage-card research-proposal">
        <div className="card-title">
          <FileText aria-hidden="true" />
          <h3>{t(result.draft_proposal ? "Revised Proposal" : "Proposal Draft")}</h3>
        </div>
        <button type="button" className="secondary-button" onClick={() => downloadProposal(
          proposalMarkdown(result.topic, proposal, proposalPapers, t("References")),
        )}>{t("Download proposal Markdown")}</button>
        <ResearchProposalText value={proposal} links={citations.links} />
      </section>

      {citations.missing.size ? <p role="status">{t("Some citations could not be matched to retrieved evidence.")}</p> : null}

      {citations.used.size && !hasProposalBibliography(proposal) ? <section className="input-panel">
        <h3>{t("References")}</h3>
        <ul>{Array.from(citations.used, (paper) => <li key={paper.url + paper.title}>
          <a href={sourceHref(paper)}>{referenceLine(paper)}</a>
        </li>)}</ul>
      </section> : null}

      {result.report_references && Object.keys(result.report_references).length ? <details className="evidence-reference-index">
        <summary>{t("Evidence reference IDs")}</summary>
        <dl>{Object.keys(result.report_references).map((id) => {
          const source = citations.resolve(id.toUpperCase());
          if (!source) return null;
          return <div key={id} id={"evidence-" + id.toUpperCase()}>
            <dt><a href={sourceHref(source.paper)}>{source.paper.title}</a></dt>
            <dd><code>{id}</code>{source.binding.excerpt ? <p>{source.binding.excerpt}</p> : null}</dd>
          </div>;
        })}</dl>
      </details> : null}

      <PaperSection papers={result.papers} />
      {result.evaluation
        ? <EvaluationPanel evaluation={result.evaluation} fallbackReason={result.metrics?.fallback_reason}
            execution={execution} />
        : execution?.revision_stop_reason !== "design_not_ready"
          ? <p role="status">{t(execution?.evaluation_status === "incomplete" ? "Evaluation incomplete" : "Evaluation unavailable")}</p>
          : null}
      {result.agent_execution ? <details className="input-panel">
        <summary>{t("Agent decisions and evidence")}</summary>
        {result.agent_execution.completion_status === "partial" ? <p role="status">{t("Evidence or review limitations remain in this draft")}</p> : null}
        <pre className="saved-artifact">{JSON.stringify(result.agent_execution, null, 2)}</pre>
      </details> : null}
      {result.claim_audit_status === "unavailable" ? (
        <p role="status">{t("Key claims could not be checked against the retrieved evidence.")}</p>
      ) : result.claim_evidence?.length ? (
        <p role="status">
          {t("Key claims and evidence —")}{result.claim_evidence.filter((item) => item.status === "supported").length} {t("supported,")}{" "}{result.claim_evidence.filter((item) => item.status === "needs_verification").length} {t("need verification.")}</p>
      ) : null}
      <IntermediateOutputs key={result.run_id || result.metrics?.retrieval_snapshot_id || result.topic} result={result} />
    </div>
  );
}

function IntermediateOutputs({ result }: { result: ResearchResult }) {
  const fulltext = (result.embedding_analysis?.retrieval_database as { fulltext?: {
    documents?: { paper_id: string; status: string; partial?: boolean; indexed_chunks?: number; total_chunks?: number;
      visuals?: { status: string }[]; warnings?: string[] }[];
    selected_chunks?: { id: string; paper_id: string; page: number; page_end?: number; text: string; url: string;
      section_path?: string[]; kind?: string; selection_score?: number; novelty?: number; relevance?: number; best_stage?: string }[];
    selection?: { method?: string; reranker_status?: string; context_characters?: number; context_budget?: number };
  }} | undefined)?.fulltext;
  const hasLiterature = Boolean(
    result.literature_themes?.length || result.evidence_notes?.length ||
    Object.keys(result.embedding_analysis || {}).length || result.claim_evidence?.length
  );
  const hasProcess = Boolean(
    result.draft_proposal || result.proposal_critique || result.proposal_logic_graph || result.group_selection
  );
  if (!hasLiterature && !hasProcess && !result.metrics && !result.execution_config) return null;

  return (
    <details className="intermediate-outputs">
      <summary>{t("Intermediate Outputs")}</summary>
      <div className="intermediate-content">
        {hasLiterature ? (
          <details className="intermediate-category">
            <summary>{t("Literature Analysis")}</summary>
            <div className="intermediate-content">
              {result.literature_themes?.length ? <LiteratureThemesPanel themes={result.literature_themes} /> : null}
              {result.evidence_notes?.length ? <EvidenceNotesPanel notes={result.evidence_notes} /> : null}
              {fulltext?.documents?.length ? <section className="panel-section">
                <h3>{t("PDF evidence")}</h3>
                <p>{t("Full-text retrieval may use abstracts when a PDF is unavailable.")}</p>
                {fulltext.selection ? <p>{t("Evidence selection")}: {fulltext.selection.method} · {fulltext.selection.context_characters}/{fulltext.selection.context_budget}</p> : null}
                {fulltext.selection?.reranker_status ? <p>{t(fulltext.selection.reranker_status)}</p> : null}
                {fulltext.documents.map((document) => <p key={document.paper_id}>
                  {document.paper_id}: {t(document.status)}{document.partial ? ` · ${t("Partial extraction")}` : ""}
                  {document.indexed_chunks !== undefined ? ` · ${document.indexed_chunks}/${document.total_chunks} ${t("Indexed passages")}` : ""}
                  {document.visuals?.length ? ` · OCR ${document.visuals.filter(v => v.status === "ocr_transcribed").length}/${document.visuals.length}` : ""}
                </p>)}
                {fulltext.selected_chunks?.map((chunk) => <article className="theme-card" key={chunk.id}>
                  <a href={`${chunk.url}#page=${chunk.page}`} target="_blank" rel="noreferrer">{chunk.paper_id} · {t("PDF page")} {chunk.page}{chunk.page_end && chunk.page_end !== chunk.page ? `–${chunk.page_end}` : ""}</a>
                  <p>{chunk.section_path?.join(" › ")} · {t(chunk.kind || "text")} · {t(chunk.best_stage || "topic")}</p>
                  {typeof chunk.selection_score === "number" ? <small>
                    {t("Relevance")}: {chunk.relevance?.toFixed(3)} · {t("Evidence novelty proxy")}: {chunk.novelty?.toFixed(3)} · {t("Selection score")}: {chunk.selection_score.toFixed(3)}
                  </small> : null}
                  {chunk.kind === "figure_ocr" ? <p>{t("OCR transcription only; diagram relations and chart values are unverified.")}</p> : null}
                  <p>{chunk.text}</p><small>{chunk.id}</small>
                </article>)}
              </section> : null}
              {Object.keys(result.embedding_analysis || {}).length > 0 && result.embedding_analysis ? (
                <EmbeddingEvidencePanel analysis={result.embedding_analysis} />
              ) : null}
              {result.claim_evidence?.length ? (
                <section className="panel-section">
                  <h3>{t("Key claims and evidence")}</h3>
                  {result.claim_evidence.map((item, index) => (
                    <article className="theme-card" key={index}>
                      <p>{item.claim}</p>
                      <p>{item.status === "supported" ? `${item.paper_id}: ${item.excerpt}` : t("Needs verification")}</p>
                      {item.semantic_reviewed !== undefined ? <p>
                        {t(item.quote_matched ? "Quote matched" : "Quote unverified")} · {t(item.semantic_reviewed ? "Semantically reviewed" : "Semantic review pending")} · {t(item.human_verified ? "Human verified" : "Human verification pending")}
                      </p> : null}
                      {item.evidence_scope === "fulltext" ? <p>{t("PDF page")}: {item.page}{item.page_end && item.page_end !== item.page ? `–${item.page_end}` : ""} · {item.fulltext_chunk_id}</p> : null}
                    </article>
                  ))}
                </section>
              ) : null}
            </div>
          </details>
        ) : null}
        {hasProcess ? (
          <details className="intermediate-category">
            <summary>{t("Generation & Revision")}</summary>
            <div className="intermediate-content">
              {result.draft_proposal ? (
                <section className="stage-card">
                  <h3>{t("Original Draft")}</h3>
                  <p>{result.draft_proposal}</p>
                </section>
              ) : null}
              {result.proposal_critique ? <CritiquePanel critique={result.proposal_critique} /> : null}
              {result.proposal_logic_graph ? <LogicGraphPanel graph={result.proposal_logic_graph} /> : null}
              {result.group_selection ? <GroupSelectionPanel selection={result.group_selection} /> : null}
            </div>
          </details>
        ) : null}
        {result.metrics || result.execution_config ? (
          <details className="intermediate-category">
            <summary>{t("Run Record")}</summary>
            <div className="intermediate-content">
              {result.metrics ? <MetricsPanel metrics={result.metrics} /> : null}
              {result.execution_config ? <section><h3>{t("Execution configuration")}</h3>
                <div className="metrics-grid">{Object.entries(result.execution_config).map(([key, value]) => (
                  <CritiqueItem key={key} label={key} value={value} />
                ))}</div></section> : null}
            </div>
          </details>
        ) : null}
      </div>
    </details>
  );
}

function ExperimentView({ result }: { result: ExperimentResult }) {
  const [selectedRunIndex, setSelectedRunIndex] = useState(0);
  const selectedRun = result.runs[selectedRunIndex];

  return (
    <div className="result-stack">
      <header className="result-header">
        <div>
          <p className="overline">{t("Experiment")}{result.experiment_id}</p>
          <h2>{result.topic}</h2>
          <p>{t("Retrieval query:")}{result.retrieval_query}</p>
        </div>
      </header>

      <SummaryTable title="Quality Comparison" rows={result.quality_comparison} />
      <SummaryTable title="Stability And Cost" rows={result.stability_cost} />
      <RunTable runs={result.runs} selectedIndex={selectedRunIndex} onSelect={setSelectedRunIndex} />
      {selectedRun ? (
        <section className="selected-run">
          <header className="result-header compact">
            <div>
              <p className="overline">
                {t("Selected Run")}{selectedRun.run_index || selectedRunIndex + 1} | {conditionLabel(selectedRun.condition)}
              </p>
              <h3>{selectedRun.topic}</h3>
            </div>
          </header>
          <ResearchResultView result={selectedRun} demoMode={false} />
        </section>
      ) : null}
    </div>
  );
}

function SummaryTable({ title, rows }: { title: string; rows: Array<Record<string, string | number | null>> }) {
  const columns = Array.from(new Set(rows.flatMap((row) => Object.keys(row))));
  return (
    <section className="table-panel">
      <div className="card-title">
        <BarChart3 aria-hidden="true" />
        <h3>{t(title)}</h3>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {columns.map((column) => (
                <th key={column}>{t(formatColumn(column))}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={`${title}-${index}`}>
                {columns.map((column) => (
                  <td key={column}>{formatCell(row[column])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function RunTable({
  runs,
  selectedIndex,
  onSelect
}: {
  runs: ResearchResult[];
  selectedIndex: number;
  onSelect: (index: number) => void;
}) {
  return (
    <section className="table-panel">
      <div className="card-title">
        <ClipboardList aria-hidden="true" />
        <h3>{t("Experiment Runs")}</h3>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>{t("Run")}</th>
              <th>{t("Condition")}</th>
              <th>{t("Average Score")}</th>
              <th>{t("Latency")}</th>
              <th>{t("Tokens")}</th>
              <th>{t("Papers")}</th>
              <th>{t("Completeness")}</th>
              <th>{t("Result")}</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((run, index) => (
              <tr className={selectedIndex === index ? "selected-row" : ""} key={`${run.condition}-${run.run_index || index}`}>
                <td>{run.run_index || index + 1}</td>
                <td>{conditionLabel(run.condition)}</td>
                <td>{run.evaluation ? averageScore(run.evaluation).toFixed(2) : t("Evaluation unavailable")}</td>
                <td>{run.metrics ? `${run.metrics.latency_ms} ms` : "N/A"}</td>
                <td>{run.metrics?.total_tokens || "N/A"}</td>
                <td>{run.papers.length}</td>
                <td>
                  {run.metrics ? `${Math.round(run.metrics.required_field_completeness * 100)}%` : "N/A"}
                </td>
                <td>
                  <button className="table-action" type="button" onClick={() => onSelect(index)}>
                    {t("View")}</button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function MetricsPanel({ metrics }: { metrics: RunMetrics }) {
  const rows = [
    ["Condition", conditionLabel(metrics.condition)],
    ["Retrieval query", metrics.retrieval_query || "Same as topic"],
    ["Retrieval snapshot", metrics.retrieval_snapshot_id || "Not saved"],
    ["Model", metrics.model],
    ["Temperature", metrics.temperature.toString()],
    ["Latency", `${metrics.latency_ms} ms`],
    ["Total tokens", metrics.total_tokens ? metrics.total_tokens.toString() : "Unavailable"],
    ["Field completeness", `${Math.round(metrics.required_field_completeness * 100)}%`],
    ["JSON valid", metrics.json_valid ? "Yes" : "No"],
    ["Fallback reason", metrics.fallback_reason || "None"]
  ];

  return (
    <section className="metrics-panel">
      <div className="card-title">
        <BarChart3 aria-hidden="true" />
        <h3>{t("Experiment Record")}</h3>
      </div>
      <div className="metrics-grid">
        {rows.map(([label, value]) => (
          <div key={label}>
            <span>{t(label)}</span>
            <strong>{value}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

function CritiquePanel({ critique }: { critique: Record<string, unknown> }) {
  return (
    <section className="group-panel">
      <div className="card-title">
        <ClipboardList aria-hidden="true" />
        <h3>{t("Stage-Aware Draft Critique")}</h3>
      </div>
      <div className="metrics-grid">
        {Object.entries(critique).map(([key, value]) => (
          <CritiqueItem key={key} label={key} value={value} />
        ))}
      </div>
    </section>
  );
}

function CritiqueItem({ label, value }: { label: string; value: unknown }) {
  const displayLabel = label.replaceAll("_", " ");
  if (Array.isArray(value)) {
    return (
      <div className="critique-block">
        <span>{t(displayLabel)}</span>
        <div className="critique-subgrid">
          {value.map((item, index) => (
            <CritiqueItem key={`${label}-${index}`} label={`${index + 1}`} value={item} />
          ))}
        </div>
      </div>
    );
  }

  if (value && typeof value === "object" && !Array.isArray(value)) {
    return (
      <div className="critique-block">
        <span>{displayLabel}</span>
        <div className="critique-subgrid">
          {Object.entries(value as Record<string, unknown>).map(([childKey, childValue]) => (
            <CritiqueItem key={childKey} label={childKey} value={childValue} />
          ))}
        </div>
      </div>
    );
  }

  return (
    <div>
      <span>{displayLabel}</span>
      <strong>{t(String(value ?? "Not recorded"))}</strong>
    </div>
  );
}

function GroupSelectionPanel({ selection }: { selection: NonNullable<ResearchResult["group_selection"]> }) {
  const stages = [
    ["Gap Candidates", selection.gap],
    ["Hypothesis Candidates", selection.hypothesis],
    ["Methodology Candidates", selection.methodology]
  ] as const;

  return (
    <section className="group-panel">
      <div className="card-title">
        <BarChart3 aria-hidden="true" />
        <h3>{t("Group-Based Candidate Selection")}</h3>
      </div>
      <div className="candidate-stage-grid">
        {stages.map(([title, stage]) =>
          stage ? (
            <article className="candidate-stage" key={title}>
              <h4>{t(title)}</h4>
              <p className="selected-text">{stage.selected_text || "No selected candidate recorded."}</p>
              {stage.candidates?.length ? (
                <div className="candidate-list">
                  {stage.candidates.map((candidate, index) => (
                    <div
                      className={candidate.id === stage.selected_id ? "candidate selected-candidate" : "candidate"}
                      key={candidate.id || `${title}-${index}`}
                    >
                      <strong>
                        {candidate.id || `candidate_${index + 1}`}
                        {candidate.total !== null && candidate.total !== undefined ? ` | total ${candidate.total}` : ""}
                      </strong>
                      <p>{candidate.text || ""}</p>
                      {candidate.reason ? <span>{candidate.reason}</span> : null}
                    </div>
                  ))}
                </div>
              ) : null}
            </article>
          ) : null
        )}
      </div>
    </section>
  );
}

function EmptyState() {
  return (
    <div className="empty-state">
      <ClipboardList aria-hidden="true" />
      <h2>{t("Ready for testing")}</h2>
      <p>{t("Enter a topic, run demo data, or connect to the backend endpoint.")}</p>
    </div>
  );
}

function LoadingState({ label }: { label: string }) {
  return (
    <div className="empty-state">
      <Loader2 className="spin" aria-hidden="true" />
      <h2>{t(label)}</h2>
      <p>{t("The backend runs selected conditions sequentially to reduce rate-limit risk.")}</p>
    </div>
  );
}

function ErrorMessage({ message }: { message: string }) {
  return (
    <div className="message error">
      <AlertCircle aria-hidden="true" />
      <span>{t(message)}</span>
    </div>
  );
}

function PaperSection({ papers }: { papers: Paper[] }) {
  return (
    <section className="panel-section">
      <h3>{t("Retrieved Papers")}</h3>
      <ul className="paper-links">
        {papers.map((paper, index) => (
          <li key={`${paper.title}-${index}`}>
            <a href={paper.url} target="_blank" rel="noreferrer">
              {paper.title}
            </a>
          </li>
        ))}
      </ul>
    </section>
  );
}

function LiteratureThemesPanel({ themes }: { themes: NonNullable<ResearchResult["literature_themes"]> }) {
  return (
    <section className="panel-section">
      <div className="card-title">
        <BookOpen aria-hidden="true" />
        <h3>{t("Literature Themes")}</h3>
      </div>
      <div className="theme-grid">
        {themes.map((theme, index) => (
          <article className="theme-card" key={`${theme.theme}-${index}`}>
            <h4>{theme.theme}</h4>
            <p className="paper-meta">{t("Papers:")}{theme.paper_indices.join(", ")}</p>
            <p>{theme.summary}</p>
            {theme.limitations ? <p><strong>{t("Limitations:")}</strong> {theme.limitations}</p> : null}
            {theme.gap_relevance ? <p><strong>{t("Gap relevance:")}</strong> {theme.gap_relevance}</p> : null}
          </article>
        ))}
      </div>
    </section>
  );
}

function EvidenceNotesPanel({ notes }: { notes: NonNullable<ResearchResult["evidence_notes"]> }) {
  return (
    <section className="panel-section">
      <div className="card-title">
        <BookOpen aria-hidden="true" />
        <h3>{t("Evidence Notes")}</h3>
      </div>
      <div className="theme-grid">
        {notes.map((note, index) => note.paper_id ? (
          <article className="theme-card" key={`${note.paper_id}-${index}`}>
            <h4>{note.paper_id}: {note.title || "Untitled paper"}</h4>
            {note.source_excerpt ? <p><strong>{t("Abstract excerpt:")}</strong> {note.source_excerpt}</p> : null}
            {note.problem ? <p><strong>{t("Problem:")}</strong> {note.problem}</p> : null}
            {note.method ? <p><strong>{t("Method:")}</strong> {note.method}</p> : null}
            {note.evidence ? <p><strong>{t("Evidence:")}</strong> {note.evidence}</p> : null}
            {note.limitation ? <p><strong>{t("Limitation:")}</strong> {note.limitation}</p> : null}
            {note.gap_relevance ? <p><strong>{t("Gap relevance:")}</strong> {note.gap_relevance}</p> : null}
          </article>
        ) : (
          <article className="theme-card" key={`unbound-${index}`}>
            <p>{t("This note could not be linked to a source abstract.")}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

function EmbeddingEvidencePanel({ analysis }: { analysis: Record<string, unknown> }) {
  return (
    <section className="group-panel">
      <div className="card-title">
        <Search aria-hidden="true" />
        <h3>{t("Embedding Evidence")}</h3>
      </div>
      <div className="metrics-grid">
        {Object.entries(analysis).map(([key, value]) => (
          <CritiqueItem key={key} label={key} value={value} />
        ))}
      </div>
    </section>
  );
}

function LogicGraphPanel({ graph }: { graph: NonNullable<ResearchResult["proposal_logic_graph"]> }) {
  return (
    <section className="group-panel">
      <div className="card-title">
        <BrainCircuit aria-hidden="true" />
        <h3>{t("Proposal Logic Graph")}</h3>
      </div>
      <div className="metrics-grid">
        {Object.entries(graph).map(([key, value]) => (
          <CritiqueItem key={key} label={key} value={value} />
        ))}
      </div>
    </section>
  );
}

function EvaluationPanel({ evaluation, fallbackReason, execution }: {
  evaluation: Evaluation;
  fallbackReason?: string | null;
  execution?: AgentExecution | null;
}) {
  const evidenceStatus = execution?.report_quality?.evidence_status;
  const limited = execution?.evaluation_assessment?.evidence_limited
    ?? (evidenceStatus === "abstract_only" || evidenceStatus === "none");
  const scores = [
    ["Clarity", evaluation.clarity],
    ["Logic", evaluation.logic],
    ["Novelty", evaluation.novelty],
    ["Feasibility", evaluation.feasibility],
    ["Literature Alignment", evaluation.literature_alignment],
    ["PhD-Level Quality", evaluation.phd_level_quality],
    ["Presentation", evaluation.presentation]
  ].filter(([, score]) => typeof score === "number") as Array<[string, number]>;

  return (
    <section className="evaluation-panel">
      <div className="card-title">
        <BarChart3 aria-hidden="true" />
        <h3>{t("Self-Evaluation")}</h3>
      </div>

      {typeof evaluation.weighted_total === "number" ? (
        <div className="final-score-card">
          <span>{t(limited ? "Evidence-limited draft score" : "Final Proposal Score")}</span>
          <strong>{evaluation.weighted_total.toFixed(1)}/100</strong>
        </div>
      ) : (
        <div className="final-score-card unavailable">
          <span>{t("Final Proposal Score")}</span>
          <strong>{t("Not available")}</strong>
          {fallbackReason ? <p>{t("LLM evaluation fell back:")}{fallbackReason}</p> : null}
        </div>
      )}

      <div className="score-grid">
        {scores.map(([label, score]) => (
          <div className="score-card" key={label}>
            <span>{t(label)}</span>
            <strong>{score}/5</strong>
            <div className="score-track">
              <i style={{ width: `${score * 20}%` }} />
            </div>
          </div>
        ))}
      </div>

      <p>{evaluation.comments}</p>
      {evaluation.rubric_scores?.length ? <RubricScoreTable scores={evaluation.rubric_scores} /> : null}
    </section>
  );
}

function RubricScoreTable({ scores }: { scores: NonNullable<Evaluation["rubric_scores"]> }) {
  return (
    <div className="table-wrap rubric-table">
      <table>
        <thead>
          <tr>
            <th>{t("Criterion")}</th>
            <th>{t("Weight")}</th>
            <th>{t("Score")}</th>
            <th>{t("Level")}</th>
            <th>{t("Justification")}</th>
          </tr>
        </thead>
        <tbody>
          {scores.map((score) => (
            <tr key={score.criterion}>
              <td>{t(score.criterion)}</td>
              <td>{score.weight}</td>
              <td>{score.score}</td>
              <td>{score.level}</td>
              <td>{score.justification}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function buildStages(result: ResearchResult) {
  return [
    { title: "Research Question", value: result.question, icon: BrainCircuit },
    { title: "Literature Summary", value: result.summary, icon: BookOpen },
    { title: "Scholarly Positioning", value: result.scholarly_positioning, icon: BookOpen },
    { title: "Domain Router", value: result.domain_router, icon: ClipboardList },
    { title: "Research Scope", value: result.research_scope, icon: ClipboardList },
    { title: "Concept Definition", value: result.concept_definition, icon: BrainCircuit },
    { title: "Technical Feasibility", value: result.technical_feasibility, icon: ClipboardList },
    { title: "Research Gap", value: result.gap, icon: Search },
    { title: "Theoretical Mechanism", value: result.theoretical_mechanism, icon: BrainCircuit },
    { title: "Hypothesis", value: result.hypothesis, icon: Lightbulb },
    { title: "Operationalization & Causal Check", value: result.operationalization_causal_check, icon: ClipboardList },
    { title: "Methodology", value: result.methodology, icon: FlaskConical },
    { title: "Novelty & Contribution", value: result.novelty_contribution, icon: Lightbulb },
    { title: "Failure Analysis", value: result.failure_analysis, icon: AlertCircle }
  ].filter((stage): stage is { title: string; value: string; icon: typeof BookOpen } => Boolean(stage.value));
}

function conditionLabel(condition?: ExperimentCondition): string {
  if (condition === "baseline_with_retrieval") return "C0 raw single prompt";
  if (condition === "multi_stage_with_retrieval") return "C1 multi-stage with retrieval";
  if (condition === "multi_stage_without_retrieval") return "C2 multi-stage without retrieval";
  if (condition === "multi_stage_group_selection") return "C3 group-based selection";
  return "Legacy C0 vs C1 main comparison";
}

function formatColumn(column: string): string {
  if (column === "metric") return "Metric";
  if (column === "multi_stage_minus_baseline") return "C1 - C0";
  if (column === "group_selection_minus_multi_stage") return "C3 - C1";
  return conditionLabel(column as ExperimentCondition).replace("Legacy ", "");
}

function formatCell(value: string | number | null | undefined): string {
  if (value === null || value === undefined) return "N/A";
  if (typeof value === "number") return Number.isInteger(value) ? value.toString() : value.toFixed(3);
  return value.replaceAll("_", " ");
}

function averageScore(evaluation?: Partial<Evaluation>): number {
  if (!evaluation) return 0;
  const values = [
    evaluation.clarity,
    evaluation.logic,
    evaluation.novelty,
    evaluation.feasibility,
    evaluation.literature_alignment
  ].filter((value): value is number => typeof value === "number");

  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}
