from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, model_validator

from app.paper_ids import normalize_arxiv_id, normalize_doi

ExperimentCondition = Literal[
    "baseline_with_retrieval",
    "multi_stage_with_retrieval",
    "multi_stage_without_retrieval",
    "multi_stage_group_selection",
    "main_comparison",
]
IndependentExperimentCondition = Literal[
    "baseline_with_retrieval",
    "multi_stage_with_retrieval",
    "multi_stage_without_retrieval",
    "multi_stage_group_selection",
]


class ModelOptions(BaseModel):
    fulltext_mode: Literal["abstract", "auto"] = "auto"
    retrieval_mode: Literal["reuse", "refresh", "frozen"] = "reuse"
    retrieval_snapshot_id: str | None = Field(default=None, min_length=1, max_length=200)
    generation_model: str | None = Field(default=None, min_length=1, max_length=200)
    embedding_model: str | None = Field(default=None, min_length=1, max_length=200)
    reviewer_model: str | None = Field(default=None, min_length=1, max_length=200)
    temperature: float | None = Field(default=None, ge=0, le=2, allow_inf_nan=False)
    output_language: Literal["auto", "zh", "en"] = "auto"

    @model_validator(mode="after")
    def frozen_retrieval_requires_snapshot(self):
        if self.retrieval_mode == "frozen" and not self.retrieval_snapshot_id:
            raise ValueError("Frozen retrieval requires a snapshot ID")
        return self


class ResearchRequest(ModelOptions):
    allow_external_expansion: bool = True
    tool_protocol: Literal["auto", "native", "json"] = "auto"
    execution_mode: Literal["workflow", "autonomous"] = "workflow"
    retrieval_pool_group: str | None = Field(default=None, max_length=128)
    topic: str = Field(..., min_length=3, max_length=500)
    max_papers: int = Field(default=5, ge=1, le=10)
    condition: ExperimentCondition = "multi_stage_with_retrieval"
    prompt_profile: str = Field(default="default", max_length=100)
    pipeline_mode: str = Field(default="full", max_length=100)
    attention_guidance: str | None = Field(default=None, max_length=8000)
    target_revision: bool = False
    experiment_id: str | None = Field(default=None, max_length=128)
    run_index: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_autonomous_mode(self):
        if self.execution_mode == "autonomous" and (
            self.condition != "multi_stage_with_retrieval" or self.experiment_id or self.target_revision
        ):
            raise ValueError("Autonomous mode requires a standalone literature-enhanced task without target-score revision")
        return self


class BatchExperimentRequest(ModelOptions):
    topics: list[str] = Field(min_length=1, max_length=20)
    conditions: list[IndependentExperimentCondition] = Field(
        default_factory=lambda: ["multi_stage_with_retrieval"], min_length=1, max_length=4,
    )
    repeats: int = Field(default=1, ge=1, le=5)
    max_papers: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def validate_batch(self) -> "BatchExperimentRequest":
        self.topics = [topic.strip() for topic in self.topics]
        if any(not 3 <= len(topic) <= 500 for topic in self.topics):
            raise ValueError("Each topic must contain 3 to 500 characters")
        if len(set(self.topics)) != len(self.topics) or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("Topics and conditions must be distinct")
        if len(self.topics) * len(self.conditions) * self.repeats > 100:
            raise ValueError("A batch supports at most 100 tasks")
        return self


class Paper(BaseModel):
    title: str
    authors: list[str]
    abstract: str
    published: str | None = None
    url: str
    source: str = "Unknown"
    doi: str | None = None
    arxiv_id: str | None = None
    full_text_url: str | None = None
    full_text_license: str | None = None
    is_open_access: bool | None = None

    @model_validator(mode="after")
    def normalize_identifiers(self) -> "Paper":
        self.doi = normalize_doi(self.doi or "") or normalize_doi(self.url)
        self.arxiv_id = normalize_arxiv_id(self.arxiv_id or "") or normalize_arxiv_id(self.url)
        return self

    @computed_field
    @property
    def evidence_scope(self) -> Literal["metadata_only", "abstract"]:
        abstract = self.abstract.strip()
        if (
            self.source == "Local fallback"
            or not abstract
            or abstract.casefold().startswith("abstract was not available from ")
        ):
            return "metadata_only"
        return "abstract"


class LiteratureTheme(BaseModel):
    theme: str
    paper_indices: list[int]
    summary: str
    limitations: str = ""
    gap_relevance: str = ""


class EvidenceNote(BaseModel):
    paper_id: str | None
    title: str
    unbound_reason: str | None = None
    source_excerpt: str | None = None
    abstract_start: int | None = None
    abstract_end: int | None = None
    problem: str = ""
    method: str = ""
    evidence: str = ""
    limitation: str = ""
    gap_relevance: str = ""


class RubricScore(BaseModel):
    criterion: str
    weight: int
    score: float = Field(..., ge=0)
    level: str = ""
    justification: str = ""


class Evaluation(BaseModel):
    clarity: int = Field(..., ge=1, le=5)
    logic: int = Field(..., ge=1, le=5)
    novelty: int = Field(..., ge=1, le=5)
    feasibility: int = Field(..., ge=1, le=5)
    literature_alignment: int = Field(..., ge=1, le=5)
    phd_level_quality: int | None = Field(default=None, ge=1, le=5)
    presentation: int | None = Field(default=None, ge=1, le=5)
    weighted_total: float | None = Field(default=None, ge=0, le=100)
    rubric_scores: list[RubricScore] = Field(default_factory=list)
    comments: str = ""


class BaselineResult(BaseModel):
    proposal: str | None = None
    evaluation: Evaluation | None = None


class ClaimEvidence(BaseModel):
    claim: str
    status: Literal["supported", "needs_verification"]
    paper_id: str | None = None
    excerpt: str | None = None
    abstract_start: int | None = None
    abstract_end: int | None = None
    evidence_scope: Literal["abstract", "fulltext"] = "abstract"
    fulltext_chunk_id: str | None = None
    page: int | None = None
    source_start: int | None = None
    source_end: int | None = None
    page_end: int | None = None
    source_spans: list[dict[str, Any]] = Field(default_factory=list)
    source_located: bool = False
    quote_matched: bool = False
    semantic_reviewed: bool = False
    semantic_support: bool | None = None
    human_verified: bool = False


ClaimType = Literal["literature_fact", "inference", "hypothesis", "proposed_design"]
ClaimVerdict = Literal["supported", "contradicted", "insufficient", "not_applicable"]
ClaimAuditStatus = Literal["completed", "unavailable"]


class ClaimSourceLocation(BaseModel):
    paper_id: str
    paper_version_id: str
    scope: Literal["abstract", "fulltext"]
    excerpt: str
    start: int | None = None
    end: int | None = None
    chunk_id: str | None = None
    page: int | None = None
    page_end: int | None = None
    source_spans: list[dict[str, Any]] = Field(default_factory=list)


class ClaimLedgerEntry(BaseModel):
    claim: str
    claim_type: ClaimType
    verdict: ClaimVerdict
    proposal_start: int
    proposal_end: int
    source: ClaimSourceLocation | None = None


class ClaimLedger(BaseModel):
    version: Literal["claim-ledger-v1"] = "claim-ledger-v1"
    audit_status: ClaimAuditStatus
    review_method: Literal["model_with_source_validation"] = "model_with_source_validation"
    proposal_sha256: str
    retrieval_snapshot_id: str | None = None
    entries: list[ClaimLedgerEntry] = Field(default_factory=list)


class LLMCallMetrics(BaseModel):
    provider: str | None = None
    requested_model: str | None = None
    stage: str
    operation: Literal["completion", "embedding"]
    model: str
    latency_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    retry_count: int | None = None
    finish_reason: str | None = None
    error_type: str | None = None
    response_error: str | None = None
    response_validation_issues: list[str] | None = None
    response_format_type: Literal["json_schema", "json_object", "text"] | None = None
    response_json_type: str | None = None
    response_normalization: str | None = None
    response_schema: bool = False
    http_status: int | None = None


class RunMetrics(BaseModel):
    condition: ExperimentCondition
    model: str
    temperature: float
    retrieval_query: str | None = None
    retrieval_snapshot_id: str | None = None
    latency_ms: int
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    json_valid: bool = True
    required_field_completeness: float = Field(default=1.0, ge=0, le=1)
    failed_requests: int = 0
    retry_count: int = 0
    fallback_reason: str | None = None
    llm_calls: list[LLMCallMetrics] = Field(default_factory=list)


DeliveryStatus = Literal["ready", "limited", "needs_revision"]
DELIVERY_STATUSES = ("ready", "limited", "needs_revision")


def saved_concept_only(execution: Any) -> bool:
    return isinstance(execution, dict) and execution.get("revision_stop_reason") == "design_not_ready"


def saved_delivery_status(execution: Any) -> DeliveryStatus | None:
    if not isinstance(execution, dict):
        return None
    status = execution.get("delivery_status")
    if status in DELIVERY_STATUSES:
        return status
    quality = execution.get("report_quality")
    if isinstance(quality, dict) and quality.get("status") in DELIVERY_STATUSES:
        return quality["status"]
    if execution.get("completion_status") == "partial":
        return "needs_revision"
    return None


class ReportReference(BaseModel):
    paper_id: str
    page: int | None = None
    page_end: int | None = None
    excerpt: str | None = None


class ResearchResult(BaseModel):
    report_references: dict[str, ReportReference] = Field(default_factory=dict)
    delivery_status: DeliveryStatus | None = None
    agent_execution: dict[str, Any] | None = None
    execution_config: dict[str, Any] | None = None
    run_id: str | None = None
    experiment_id: str | None = None
    run_index: int | None = None
    topic: str
    condition: ExperimentCondition = "multi_stage_with_retrieval"
    retrieval_query: str | None = None
    retrieval_snapshot_id: str | None = None
    papers: list[Paper]
    literature_themes: list[LiteratureTheme] = Field(default_factory=list)
    evidence_notes: list[EvidenceNote] = Field(default_factory=list)
    claim_evidence: list[ClaimEvidence] = Field(default_factory=list)
    claim_audit_status: ClaimAuditStatus | None = None
    claim_ledger: ClaimLedger | None = None
    summary: str | None = None
    literature_tension_graph: str | None = None
    scholarly_positioning: str | None = None
    domain_router: str | None = None
    research_scope: str | None = None
    concept_definition: str | None = None
    technical_feasibility: str | None = None
    gap: str | None = None
    question: str | None = None
    research_problem_validity_check: str | None = None
    research_problem_blueprint: dict[str, Any] | None = None
    blueprint_compliance_check: dict[str, Any] | None = None
    theoretical_mechanism: str | None = None
    hypothesis: str | None = None
    operationalization_causal_check: str | None = None
    methodology: str | None = None
    novelty_contribution: str | None = None
    contribution_type_router: str | None = None
    phd_contribution_design: str | None = None
    pre_proposal_critique: str | None = None
    failure_analysis: str | None = None
    bad_proposal_pattern_detector: str | None = None
    evidence_claim_alignment: str | None = None
    proposal_logic_graph: dict[str, Any] | None = None
    proposal: str
    draft_proposal: str | None = None
    proposal_critique: dict[str, Any] | None = None
    evaluation: Evaluation | None = None
    baseline: BaselineResult | None = None
    group_selection: dict[str, Any] | None = None
    embedding_analysis: dict[str, Any] | None = None
    metrics: RunMetrics | None = None

    @model_validator(mode="before")
    @classmethod
    def read_legacy_delivery_status(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        execution = value.get("agent_execution")
        if saved_concept_only(execution):
            value = {**value, "evaluation": None, "agent_execution": {**execution, "evaluation_status": "not_applicable"}}
        if value.get("delivery_status") in DELIVERY_STATUSES:
            return value
        return {**value, "delivery_status": saved_delivery_status(execution)}


class ExperimentRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    max_papers: int = Field(default=5, ge=1, le=10)
    conditions: list[IndependentExperimentCondition] = Field(
        default_factory=lambda: ["baseline_with_retrieval", "multi_stage_with_retrieval"],
        min_length=1,
        max_length=4,
    )
    repeats: int = Field(default=1, ge=1, le=5)


class ExperimentResult(BaseModel):
    experiment_id: str
    topic: str
    retrieval_query: str
    max_papers: int
    conditions: list[IndependentExperimentCondition]
    repeats: int
    runs: list[ResearchResult]
    quality_comparison: list[dict[str, Any]]
    stability_cost: list[dict[str, Any]]


class AgentActionStats(BaseModel):
    count: int = Field(default=0, ge=0)
    mean_reward: float = 0.0
    total_reward: float = 0.0
    last_reward: float | None = None
    best_reward: float | None = None
    mean_quality: float = 0.0
    total_quality: float = 0.0
    last_quality: float | None = None
    best_quality: float = 0.0
    quality_improvement_count: int = Field(default=0, ge=0)
    mean_tokens: float = 0.0
    total_tokens: float = 0.0
    mean_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    fallback_count: int = Field(default=0, ge=0)
    fallback_rate: float = 0.0


class AgentStrategy(BaseModel):
    strategy_id: str
    condition: IndependentExperimentCondition
    max_papers: int = Field(default=5, ge=0, le=10)
    description: str = ""
    prompt_profile: str = "default"
    pipeline_mode: str = "full"
    cost_profile: str = "balanced"
    target_revision: bool = False


class AgentPolicyState(BaseModel):
    algorithm: str = "epsilon_greedy_quality_max_bandit"
    epsilon: float = Field(default=0.2, ge=0, le=1)
    episodes: int = Field(default=0, ge=0)
    strategies: dict[str, AgentStrategy] = Field(default_factory=dict)
    actions: dict[str, AgentActionStats]
    attention_weights: dict[str, float] = Field(default_factory=dict)
    best_action: str | None = None
    updated_at: str | None = None
    warm_started_from_runs: int = Field(default=0, ge=0)


class AgentRewardBreakdown(BaseModel):
    quality_score: float
    quality_reward: float
    high_score_bonus: float = 0.0
    target_score_bonus: float = 0.0
    quality_record_bonus: float = 0.0
    near_target_bonus: float = 0.0
    target_gap_penalty: float = 0.0
    token_penalty: float = 0.0
    latency_penalty: float = 0.0
    completeness_bonus: float = 0.0
    fallback_penalty: float = 0.0
    reward: float


class AgentTrainingRequest(BaseModel):
    topics: list[str] = Field(..., min_length=1, max_length=50)
    episodes: int = Field(default=4, ge=1, le=100)
    max_papers: int = Field(default=5, ge=1, le=10)
    epsilon: float | None = Field(default=None, ge=0, le=1)
    warm_start: bool = True
    warm_start_max_runs: int | None = Field(default=60, ge=1, le=500)
    strategy_ids: list[str] | None = Field(default=None, min_length=1, max_length=20)


class AgentTrainingEpisode(BaseModel):
    episode: int
    topic: str
    selected_strategy: AgentStrategy
    selected_action: IndependentExperimentCondition
    generated_strategies: list[AgentStrategy] = Field(default_factory=list)
    weakness_tags: list[str] = Field(default_factory=list)
    attention_focus: dict[str, float] = Field(default_factory=dict)
    reward: AgentRewardBreakdown
    weighted_total: float | None = None
    latency_ms: int | None = None
    total_tokens: int | None = None
    fallback_reason: str | None = None


class AgentTrainingResult(BaseModel):
    training_id: str
    episodes: list[AgentTrainingEpisode]
    policy: AgentPolicyState
