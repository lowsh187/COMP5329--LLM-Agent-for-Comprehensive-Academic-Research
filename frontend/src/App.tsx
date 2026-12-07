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
import { BatchExperiment } from "./BatchExperiment";
import { ModelSettingsFields } from "./ModelSettingsFields";
import { t, useLanguage, setLanguage } from "./i18n";
import type { ModelSettings, PartialResearchResult } from "./types";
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
  const page = route.startsWith("experiment") ? "experiment" : "single";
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
          </div>

          {page === "single" && !resultId ? <label className="check-row">
            <input type="checkbox" checked={demoMode} onChange={(event) => setDemoMode(event.target.checked)} />
            {t("Use demo data while backend is unavailable")}</label> : null}
        </aside>

        <section className="content">
          {page === "experiment" ? <BatchExperiment batchId={batchId} /> : resultId ? (
            <SavedResearchResult key={resultId} jobId={resultId} />
          ) : <SingleRunPage demoMode={demoMode} />}
        </section>
      </section>
    </main>
  );
}

function SavedResearchResult({ jobId }: { jobId: string }) {
  const [result, setResult] = useState<ResearchResult | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setError("");
    setResult(null);
    readResearchResult(jobId, controller.signal)
      .then((value) => { if (!controller.signal.aborted) setResult(value); })
      .catch((err) => { if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Unable to load result"); });
    return () => controller.abort();
  }, [jobId, retry]);
  if (error) return <div role="alert"><p>{t(error)}</p><button onClick={() => setRetry((value) => value + 1)}>{t("Try again")}</button></div>;
  return result ? <ResearchResultView result={result} demoMode={false} /> : <LoadingState label="Loading saved result" />;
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

function PartialResultView({ result }: { result: PartialResearchResult }) {
  return (
    <section className="input-panel">
      <h2>{t("Saved research artifacts")}</h2>
      <p>{result.topic}</p>
      <p>{t(result.evaluation_status === "completed" ? "Evaluation completed" : "Evaluation unavailable")}</p>
      <p>{t("Recorded model calls")} {result.llm_calls.length} · {t("Recorded tokens")} {result.total_tokens}
        {result.usage_incomplete ? ` · ${t("Usage incomplete")}` : ""}</p>
      {result.llm_calls.filter((call) => call.error_type).map((call, index) => (
        <p key={index}>{call.stage} · {call.response_error || call.error_type}</p>
      ))}
      {result.evaluation ? <EvaluationPanel evaluation={result.evaluation} /> : null}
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

function ResearchResultView({ result, demoMode }: { result: ResearchResult; demoMode: boolean }) {
  const stages = useMemo(() => buildStages(result), [result]);
  const retrieval = result.embedding_analysis?.retrieval_database as { quality?: string } | undefined;

  return (
    <div className="result-stack">
      <header className="result-header">
        <div>
          <p className="overline">
            {t(demoMode ? "Demo data" : "Backend integration")} | {t(conditionLabel(result.condition))}
          </p>
          <h2>{result.topic}</h2>
        </div>
      </header>

      <PaperSection papers={result.papers} />
      {retrieval && result.retrieval_snapshot_id ? <p>
        {t("Literature version ID")}: <code>{result.retrieval_snapshot_id}</code>
        {retrieval.quality === "limited" ? ` — ${t("Fewer suitable papers were found. Refresh to search for more.")}` : ""}
      </p> : null}

      {stages.length ? (
        <section className="stage-grid">
          {stages.map((stage) => (
            <article className="stage-card" key={t(stage.title)}>
              <div className="card-title">
                <stage.icon aria-hidden="true" />
                <h3>{stage.title}</h3>
              </div>
              <p>{stage.value}</p>
            </article>
          ))}
        </section>
      ) : null}

      <section className="stage-card">
        <div className="card-title">
          <FileText aria-hidden="true" />
          <h3>{t(result.draft_proposal ? "Revised Proposal" : "Proposal Draft")}</h3>
        </div>
        <p>{result.proposal}</p>
      </section>

      {result.agent_execution ? <section className="input-panel" aria-label={t("Evidence and review status")}>
        {result.delivery_status ? <h3>{t(deliveryLabels[result.delivery_status])}</h3> : null}
        <p>{t("Generated research draft; scientific validity has not been independently verified.")}</p>
        {(result.agent_execution.report_quality as { evidence_status?: string } | undefined)?.evidence_status === "abstract_only"
          ? <p role="status">{t("Evidence is limited to abstracts; no body passages were read.")}</p> : null}
        {result.agent_execution.stop_reason !== "evidence_ready"
          ? <p role="status">{t("Evidence collection stopped within its limits; sufficiency was not confirmed.")}</p> : null}
        {(result.agent_execution.report_quality as { unresolved_requirements?: string[] } | undefined)?.unresolved_requirements?.length
          ? <ul>{(result.agent_execution.report_quality as { unresolved_requirements: string[] }).unresolved_requirements.map((item, i) => <li key={i}>{item}</li>)}</ul> : null}
        <p>{t("Automated model score; it is not independent quality certification.")}</p>
      </section> : null}
      {result.evaluation
        ? <EvaluationPanel evaluation={result.evaluation} fallbackReason={result.metrics?.fallback_reason} />
        : <p role="status">{t("Evaluation unavailable")}</p>}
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

function EvaluationPanel({ evaluation, fallbackReason }: { evaluation: Evaluation; fallbackReason?: string | null }) {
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
          <span>{t("Final Proposal Score")}</span>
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
    { title: "Literature Summary", value: result.summary, icon: BookOpen },
    { title: "Scholarly Positioning", value: result.scholarly_positioning, icon: BookOpen },
    { title: "Domain Router", value: result.domain_router, icon: ClipboardList },
    { title: "Research Scope", value: result.research_scope, icon: ClipboardList },
    { title: "Concept Definition", value: result.concept_definition, icon: BrainCircuit },
    { title: "Technical Feasibility", value: result.technical_feasibility, icon: ClipboardList },
    { title: "Research Gap", value: result.gap, icon: Search },
    { title: "Research Question", value: result.question, icon: BrainCircuit },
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
