import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { cancelExperimentBatch, readExperimentBatch, submitExperimentBatch } from "./api";
import type { ExperimentBatch, IndependentExperimentCondition } from "./types";
import type { ModelSettings } from "./types";
import { ModelSettingsFields } from "./ModelSettingsFields";
import { t } from "./i18n";

const conditions: Array<[IndependentExperimentCondition, string]> = [
  ["baseline_with_retrieval", "C0 Single prompt"],
  ["multi_stage_with_retrieval", "C1 Multi-stage with retrieval"],
  ["multi_stage_without_retrieval", "C2 Multi-stage without retrieval"],
  ["multi_stage_group_selection", "C3 Candidate selection"]
];

export function BatchExperiment({ batchId }: { batchId: string | null }) {
  const [modelSettings, setModelSettings] = useState<ModelSettings>({});
  const [settingsReady, setSettingsReady] = useState(false);
  const [topics, setTopics] = useState("");
  const [selected, setSelected] = useState<IndependentExperimentCondition[]>(["multi_stage_with_retrieval"]);
  const [repeats, setRepeats] = useState(1);
  const [papers, setPapers] = useState(5);
  const [batch, setBatch] = useState<ExperimentBatch | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const submission = useRef<{ payload: string; key: string } | null>(null);
  const parsedTopics = topics.split(/\r?\n/).map((topic) => topic.trim()).filter(Boolean);
  const taskCount = parsedTopics.length * selected.length * repeats;

  useEffect(() => {
    setBatch(null);
    setError("");
    if (!batchId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await readExperimentBatch(batchId!, controller.signal);
        if (controller.signal.aborted) return;
        setBatch(next);
        if (next.tasks.some((task) => task.status === "queued" || task.status === "running")) {
          timer = setTimeout(() => void poll(), 3000);
        }
      } catch (err) {
        if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Unable to load experiment");
      }
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [batchId, retry]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    const request = { topics: parsedTopics, conditions: selected, repeats, max_papers: papers, ...modelSettings };
    const payload = JSON.stringify(request);
    if (!submission.current || submission.current.payload !== payload) {
      submission.current = { payload, key: crypto.randomUUID() };
    }
    setBusy(true);
    try {
      const next = await submitExperimentBatch(request, submission.current.key);
      submission.current = null;
      localStorage.setItem("last-research-batch", next.id);
      window.location.hash = `experiment=${next.id}`;
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to submit experiment");
    } finally {
      setBusy(false);
    }
  }

  async function cancel() {
    if (!batchId) return;
    setBusy(true);
    try {
      setBatch(await cancelExperimentBatch(batchId));
      setRetry((value) => value + 1);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Unable to cancel experiment");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="page-stack">
      <h2>{t("Batch Experiments")}</h2>
      {!batchId ? (
        <form className="input-panel" onSubmit={(event) => void submit(event)}>
          <label htmlFor="batch-topics">{t("Research topics — one per line")}</label>
          <textarea id="batch-topics" rows={7} value={topics} onChange={(event) => setTopics(event.target.value)} required />
          <fieldset className="batch-conditions">
            <legend>{t("Workflow conditions")}</legend>
            {conditions.map(([value, label]) => (
              <label className="check-row" key={value}>
                <input type="checkbox" checked={selected.includes(value)} onChange={(event) => {
                  setSelected((old) => event.target.checked ? [...old, value] : old.filter((item) => item !== value));
                }} />
                {t(label)}
              </label>
            ))}
          </fieldset>
          <div className="form-grid">
            <label>{t("Repeats per condition")}<input type="number" min={1} max={5} value={repeats} onChange={(event) => setRepeats(Number(event.target.value))} />
            </label>
            <label>{t("Papers per task")}<input type="number" min={1} max={10} value={papers} onChange={(event) => setPapers(Number(event.target.value))} />
            </label>
          </div>
          <ModelSettingsFields value={modelSettings} onChange={setModelSettings} onReady={setSettingsReady} disabled={busy} />
          <p>{taskCount} {t("tasks. Starting this batch uses the configured model API and incurs usage charges.")}</p>
          <button type="submit" disabled={busy || !settingsReady || taskCount < 1 || taskCount > 100 || parsedTopics.length > 20 || !Number.isInteger(taskCount)}>
            {t(busy ? "Submitting…" : "Start batch")}
          </button>
          <p>{t("Up to 20 topics and 100 tasks per batch. Tasks continue in the background after closing this page.")}</p>
          {localStorage.getItem("last-research-batch") ? (
            <a href={`#experiment=${localStorage.getItem("last-research-batch")}`}>{t("Open last experiment")}</a>
          ) : null}
        </form>
      ) : null}
      {error ? <div role="alert"><p>{t(error)}</p><button onClick={() => setRetry((value) => value + 1)}>{t("Check again")}</button></div> : null}
      {batchId && !batch && !error ? <p role="status">{t("Loading experiment…")}</p> : null}
      {batch ? (
        <>
          <div className="samples">
            <span role="status">{batch.tasks.filter((task) => !["queued", "running"].includes(task.status)).length} / {batch.tasks.length} {t("finished")}</span>
            {batch.tasks.some((task) => ["queued", "running"].includes(task.status)) ? (
              <button disabled={busy} onClick={() => void cancel()}>{t("Cancel unfinished tasks")}</button>
            ) : null}
            <a href="#experiment">{t("New experiment")}</a>
          </div>
          <section className="table-panel">
            <p>{t("Final scores use the workflow’s self-evaluation rubric.")}</p>
            <div className="table-wrap">
              <table>
                <thead><tr><th>{t("Topic")}</th><th>{t("Condition")}</th><th>{t("Repeat")}</th><th>{t("Status")}</th><th>{t("Final score / 100")}</th><th>{t("Result")}</th></tr></thead>
                <tbody>{batch.tasks.map((task) => (
                  <tr key={task.id}>
                    <td>{task.topic}</td>
                    <td>{t(conditions.find(([value]) => value === task.condition)?.[1] || task.condition)}</td>
                    <td>{task.repeat}</td>
                    <td>{t(task.status)}{task.error ? ` (${t(task.error)})` : ""}</td>
                    <td>{task.score == null ? "—" : task.score.toFixed(1)}</td>
                    <td>{task.status === "succeeded" ? <a href={`#result=${task.id}`} target="_blank" rel="noreferrer">{t("View result")}</a> : "—"}</td>
                  </tr>
                ))}</tbody>
              </table>
            </div>
          </section>
        </>
      ) : null}
    </div>
  );
}
