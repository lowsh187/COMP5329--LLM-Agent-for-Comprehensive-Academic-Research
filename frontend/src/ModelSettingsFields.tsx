import { useEffect, useState } from "react";
import { readModelCatalog } from "./api";
import { t } from "./i18n";
import type { ModelCatalog, ModelSettings } from "./types";

export function ModelSettingsFields({
  value, onChange, onReady, disabled = false,
}: {
  value: ModelSettings; onChange: (value: ModelSettings) => void;
  onReady: (ready: boolean) => void; disabled?: boolean;
}) {
  const [catalog, setCatalog] = useState<ModelCatalog | null>(null);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    onReady(false);
    setError("");
    readModelCatalog(controller.signal).then((data) => {
      if (controller.signal.aborted) return;
      setCatalog(data);
      onChange({ ...data.defaults, ...value });
      onReady(true);
    }).catch(() => { if (!controller.signal.aborted) setError("Settings unavailable"); });
    return () => controller.abort();
    // Fetch once per mount or explicit retry. User edits do not refetch or reset the settings.
  }, [retry]);

  if (error) return <div role="alert">{t(error)} <button type="button" onClick={() => setRetry((old) => old + 1)}>{t("Try again")}</button></div>;
  if (!catalog) return <p role="status">{t("Loading settings…")}</p>;
  const selected = catalog.chat_models.find((model) => model.id === value.generation_model);
  return (
    <fieldset className="batch-conditions" disabled={disabled}>
      <legend>{t("Model settings")}</legend>
      <div className="form-grid">
        <label>{t("Evidence depth")}
          <select disabled={value.retrieval_mode === "frozen"} value={value.fulltext_mode || "auto"}
            onChange={(event) => onChange({ ...value, fulltext_mode: event.target.value as ModelSettings["fulltext_mode"] })}>
            <option value="auto">{t("Prefer available PDF passages")}</option>
            <option value="abstract">{t("Abstracts only")}</option>
          </select>
        </label>
        <label>{t("Literature selection")}
          <select value={value.retrieval_mode || "reuse"} onChange={(event) => onChange({ ...value,
            retrieval_mode: event.target.value as ModelSettings["retrieval_mode"], retrieval_snapshot_id: undefined })}>
            <option value="reuse">{t("Reuse saved literature")}</option>
            <option value="refresh">{t("Find updated literature")}</option>
            <option value="frozen">{t("Use a specific literature version")}</option>
          </select>
        </label>
        {value.retrieval_mode === "frozen" ? <label>{t("Literature version ID")}
          <input required value={value.retrieval_snapshot_id || ""} onChange={(event) => onChange({ ...value, retrieval_snapshot_id: event.target.value })} />
        </label> : null}
        <label>{t("Generation model")}
          <select value={value.generation_model || ""} onChange={(event) => {
            const model = catalog.chat_models.find((item) => item.id === event.target.value)!;
            onChange({ ...value, generation_model: model.id, temperature: Math.min(model.temperature_max ?? 2, Math.max(model.temperature_min ?? 0, value.temperature ?? 0.3)) });
          }}>{catalog.chat_models.map((model) => <option key={model.id} value={model.id} disabled={model.configured === false}>
            {model.label || model.id}{model.configured === false ? ` — ${t("Not configured")}` : ""}
          </option>)}</select>
        </label>
        <label>{t("Embedding model")}
          <select value={value.embedding_model || ""} onChange={(event) => onChange({ ...value, embedding_model: event.target.value })}>
            {catalog.embedding_models.map((model) => {
              const option = catalog.embedding_options?.find((item) => item.id === model);
              return <option key={model} value={model} disabled={option?.configured === false}>{option?.label || model}{option?.configured === false ? ` — ${t("Not configured")}` : ""}</option>;
            })}
          </select>
        </label>
        <label>{t("Reviewer model")}
          <select value={value.reviewer_model || ""} onChange={(event) => onChange({ ...value, reviewer_model: event.target.value })}>
            {catalog.chat_models.map((model) => <option key={model.id} value={model.id} disabled={model.configured === false}>
              {model.label || model.id}{model.configured === false ? ` — ${t("Not configured")}` : ""}
            </option>)}
          </select>
        </label>
        <label>{t("Temperature")}
          <input type="number" step="0.1" min={selected?.temperature_min ?? 0} max={selected?.temperature_max ?? 2} required
            disabled={selected?.supports_temperature === false}
            value={value.temperature ?? 0.3} onChange={(event) => onChange({ ...value, temperature: Number(event.target.value) })} />
          {selected?.supports_temperature === false ? <span>{t("This model uses provider-controlled temperature.")}</span> : null}
        </label>
        <label>{t("Output language")}
          <select value={value.output_language || "auto"} onChange={(event) => onChange({ ...value, output_language: event.target.value as ModelSettings["output_language"] })}>
            <option value="auto">{t("Follow input")}</option><option value="zh">{t("Chinese")}</option><option value="en">{t("English")}</option>
          </select>
        </label>
      </div>
    </fieldset>
  );
}
