import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv(encoding="utf-8-sig")


def env_value(*names: str, default: str | None = None) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value and value.strip():
            return value.strip()
    return default


def openai_compatible_base_url(value: str) -> str:
    value = value.strip().rstrip("/")
    return value if value.endswith("/v1") else f"{value}/v1"


@dataclass(frozen=True)
class Settings:
    fulltext_ocr: bool = os.getenv("RESEARCH_FULLTEXT_OCR", "true").lower() == "true"
    fulltext_context_chars: int = int(os.getenv("RESEARCH_FULLTEXT_CONTEXT_CHARS", "10800"))
    fulltext_reranker_path: str | None = env_value("RESEARCH_FULLTEXT_RERANKER_PATH")
    fulltext_reranker_revision: str = os.getenv('RESEARCH_FULLTEXT_RERANKER_REVISION','1')
    visual_base_url: str | None = env_value('RESEARCH_VISUAL_BASE_URL')
    visual_model: str | None = env_value('RESEARCH_VISUAL_MODEL')
    fulltext_enabled: bool = os.getenv("RESEARCH_FULLTEXT_ENABLED", "true").lower() == "true"
    fulltext_dir: str = os.getenv("RESEARCH_FULLTEXT_DIR", "fulltext_files")
    delivery_quality_v4: bool = os.getenv("RESEARCH_DELIVERY_QUALITY_V4", "true").lower() == "true"
    staged_proposal: bool = os.getenv("RESEARCH_STAGED_PROPOSAL", "true").lower() == "true"
    rag_enabled: bool = os.getenv("RESEARCH_RAG_ENABLED", "true").lower() == "true"
    rag_candidates: int = int(os.getenv("RESEARCH_RAG_CANDIDATES", "100"))
    rag_per_source: int = int(os.getenv("RESEARCH_RAG_PER_SOURCE", "20"))
    rag_revision: str = os.getenv("RESEARCH_RAG_REVISION", "rag-v1")
    database_url: str | None = env_value("DATABASE_URL")
    research_proxy_token: str | None = env_value("RESEARCH_PROXY_TOKEN")
    jobs_per_user: int = int(os.getenv("RESEARCH_JOBS_PER_USER", "2"))
    jobs_per_minute: int = int(os.getenv("RESEARCH_JOBS_PER_MINUTE", "4"))
    job_max_attempts: int = int(os.getenv("RESEARCH_JOB_MAX_ATTEMPTS", "3"))
    job_timeout_seconds: int = int(os.getenv("RESEARCH_JOB_TIMEOUT_SECONDS", "1200"))
    token_limits_enabled: bool = os.getenv("RESEARCH_TOKEN_LIMITS_ENABLED", "false").lower() == "true"
    job_token_budget: int = int(os.getenv("RESEARCH_JOB_TOKEN_BUDGET", "500000"))
    job_call_budget: int = int(os.getenv("RESEARCH_JOB_CALL_BUDGET", "100"))
    agent_embedding_call_budget: int = int(os.getenv("RESEARCH_AGENT_EMBEDDING_CALL_BUDGET", "8"))
    job_output_tokens: int = int(os.getenv("RESEARCH_JOB_OUTPUT_TOKENS", "4096"))
    cors_allowed_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",")
        if origin.strip()
    )
    llm_api_key: str | None = env_value("LLM_API_KEY", "OPENAI_PROVIDER_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY")
    llm_base_url: str = openai_compatible_base_url(
        env_value("LLM_BASE_URL", "DEEPSEEK_BASE_URL", "OPENAI_BASE_URL", default="https://api.openai.com/v1")
        or "https://api.openai.com/v1"
    )
    llm_model: str = env_value("LLM_MODEL", "DEEPSEEK_CHAT_MODEL", "OPENAI_MODEL", "CHAT_MODEL", default="gpt-4o-mini") or "gpt-4o-mini"
    embedding_model: str = (
        env_value("EMBEDDING_MODEL", "DEEPSEEK_EMBEDDING_MODEL", default="text-embedding-3-small")
        or "text-embedding-3-small"
    )
    semantic_scholar_api_key: str | None = env_value("SEMANTIC_SCHOLAR_API_KEY")
    arxiv_max_results: int = int(env_value("ARXIV_MAX_RESULTS", default="5") or "5")
    llm_temperature: float = float(env_value("LLM_TEMPERATURE", default="0.3") or "0.3")
    llm_timeout_seconds: float = float(env_value("LLM_TIMEOUT_SECONDS", default="90") or "90")


settings = Settings()
