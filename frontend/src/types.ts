export type Paper = {
  title: string;
  authors: string[];
  abstract: string;
  published?: string | null;
  url: string;
  source?: string;
  evidence_scope?: "metadata_only" | "abstract";
};

export type Evaluation = {
  clarity: number;
  logic: number;
  novelty: number;
  feasibility: number;
  literature_alignment: number;
  phd_level_quality?: number | null;
  presentation?: number | null;
  weighted_total?: number | null;
  rubric_scores?: RubricScore[];
  comments: string;
};

export type LiteratureTheme = {
  theme: string;
  paper_indices: number[];
  summary: string;
  limitations?: string;
  gap_relevance?: string;
};

export type EvidenceNote = {
  paper_id: string | null;
  title: string;
  unbound_reason?: string | null;
  source_excerpt?: string | null;
  problem?: string;
  method?: string;
  evidence?: string;
  limitation?: string;
  gap_relevance?: string;
};

export type ResearchJob = {
  id: string;
  status: "queued" | "running" | "succeeded" | "failed" | "cancelled";
  error?: string | null;
};

export type ClaimEvidence = {
  source_located?: boolean;
  quote_matched?: boolean;
  semantic_reviewed?: boolean;
  semantic_support?: boolean | null;
  human_verified?: boolean;
  evidence_scope?: "abstract" | "fulltext";
  page?: number | null;
  fulltext_chunk_id?: string | null;
  page_end?: number | null;
  claim: string;
  status: "supported" | "needs_verification";
  paper_id?: string | null;
  excerpt?: string | null;
};

export type RubricScore = {
  criterion: string;
  weight: number;
  score: number;
  level: string;
  justification: string;
};

export type ExperimentCondition =
  | "baseline_with_retrieval"
  | "multi_stage_with_retrieval"
  | "multi_stage_without_retrieval"
  | "multi_stage_group_selection"
  | "main_comparison";

export type IndependentExperimentCondition =
  | "baseline_with_retrieval"
  | "multi_stage_with_retrieval"
  | "multi_stage_without_retrieval"
  | "multi_stage_group_selection";

export type RunMetrics = {
  condition: ExperimentCondition;
  model: string;
  temperature: number;
  retrieval_query?: string | null;
  retrieval_snapshot_id?: string | null;
  latency_ms: number;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
  total_tokens?: number | null;
  json_valid: boolean;
  required_field_completeness: number;
  failed_requests: number;
  retry_count: number;
  fallback_reason?: string | null;
};

export type DeliveryStatus = "ready" | "limited" | "needs_revision";

export type ResearchResult = {
  delivery_status?: DeliveryStatus | null;
  agent_execution?: Record<string, unknown> | null;
  execution_config?: Record<string, unknown> | null;
  run_id?: string | null;
  experiment_id?: string | null;
  run_index?: number | null;
  topic: string;
  condition?: ExperimentCondition;
  retrieval_query?: string | null;
  retrieval_snapshot_id?: string | null;
  papers: Paper[];
  literature_themes?: LiteratureTheme[];
  evidence_notes?: EvidenceNote[];
  claim_evidence?: ClaimEvidence[];
  claim_audit_status?: "completed" | "unavailable" | null;
  summary?: string | null;
  scholarly_positioning?: string | null;
  domain_router?: string | null;
  research_scope?: string | null;
  concept_definition?: string | null;
  technical_feasibility?: string | null;
  gap?: string | null;
  question?: string | null;
  theoretical_mechanism?: string | null;
  hypothesis?: string | null;
  operationalization_causal_check?: string | null;
  methodology?: string | null;
  novelty_contribution?: string | null;
  failure_analysis?: string | null;
  proposal_logic_graph?: Record<string, unknown> | null;
  proposal: string;
  draft_proposal?: string | null;
  proposal_critique?: Record<string, unknown> | null;
  evaluation: Evaluation | null;
  baseline?: {
    proposal?: string;
    evaluation?: Partial<Evaluation>;
  };
  group_selection?: GroupSelectionRecord | null;
  embedding_analysis?: Record<string, unknown> | null;
  metrics?: RunMetrics | null;
};

export type GroupCandidate = {
  id?: string;
  text?: string;
  supporting_paper_ids?: string[];
  scores?: Record<string, number>;
  total?: number | null;
  reason?: string;
};

export type GroupSelectionStage = {
  candidates?: GroupCandidate[];
  selected_id?: string | null;
  selected_text?: string | null;
  criteria?: string[];
};

export type GroupSelectionRecord = {
  gap?: GroupSelectionStage;
  hypothesis?: GroupSelectionStage;
  methodology?: GroupSelectionStage;
};

export type ModelSettings = {
  retrieval_mode?: "reuse" | "refresh" | "frozen";
  fulltext_mode?: "abstract" | "auto";
  retrieval_snapshot_id?: string;
  generation_model?: string;
  embedding_model?: string;
  reviewer_model?: string;
  temperature?: number;
  output_language?: "auto" | "zh" | "en";
};

export type ModelCatalog = {
  chat_models: Array<{ id: string; label?: string; provider?: string; configured?: boolean; temperature_min?: number; temperature_max?: number; supports_temperature?: boolean }>;
  embedding_models: string[];
  embedding_options?: Array<{ id: string; label?: string; provider?: string; configured?: boolean }>;
  defaults: ModelSettings;
};

export type ResearchRequest = ModelSettings & {
  execution_mode?: "workflow" | "autonomous";
  allow_external_expansion?: boolean;
  tool_protocol?: "auto" | "native" | "json";
  topic: string;
  max_papers: number;
  condition: ExperimentCondition;
};

export type BatchRequest = ModelSettings & {
  topics: string[];
  conditions: IndependentExperimentCondition[];
  repeats: number;
  max_papers: number;
};

export type ExperimentBatch = {
  id: string;
  tasks: Array<ResearchJob & {
    topic: string;
    condition: IndependentExperimentCondition;
    repeat: number;
    score: number | null;
  }>;
};

export type ExperimentRequest = {
  topic: string;
  max_papers: number;
  conditions: IndependentExperimentCondition[];
  repeats: number;
};

export type PartialResearchResult = {
  job_id: string;
  status: string;
  error: string | null;
  topic: string;
  completed_stages: string[];
  artifacts: Array<{ id: string; stage: string; content: Record<string, unknown> }>;
  llm_calls: Array<{ stage: string; error_type?: string | null; response_error?: string | null }>;
  total_tokens: number;
  usage_incomplete: boolean;
  evaluation_status: "completed" | "unavailable";
  evaluation: Evaluation | null;
  evidence: Record<string, unknown> | null;
};

export type ExperimentResult = {
  experiment_id: string;
  topic: string;
  retrieval_query: string;
  max_papers: number;
  conditions: IndependentExperimentCondition[];
  repeats: number;
  runs: ResearchResult[];
  quality_comparison: Array<Record<string, string | number | null>>;
  stability_cost: Array<Record<string, string | number | null>>;
};
