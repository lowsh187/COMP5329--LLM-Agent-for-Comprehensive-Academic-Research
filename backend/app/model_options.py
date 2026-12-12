import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from app.config import settings


def catalog_path() -> Path | None:
    value = os.getenv("MODEL_CATALOG_FILE", "").strip()
    if not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else Path(__file__).resolve().parent.parent / path


def catalog() -> dict | None:
    path = catalog_path()
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data.get("providers"), dict) or not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError("Invalid model catalog")
    seen = set()
    for item in data["models"]:
        if (not isinstance(item.get("id"), str) or item["id"] in seen
            or item.get("provider") not in data["providers"] or item.get("kind") not in {"chat", "embedding"}
            or not item.get("api_model")):
            raise ValueError("Invalid or duplicate model entry")
        seen.add(item["id"])
        if not 0 <= item.get("temperature_min", 0) <= item.get("temperature_max", 2) <= 2:
            raise ValueError("Invalid model temperature range")
        if item.get("token_limit_parameter", "max_tokens") not in {"max_tokens", "max_completion_tokens"}:
            raise ValueError("Invalid token limit parameter")
        if set(item.get("request_options", {})) - {"reasoning_effort", "extra_body"}:
            raise ValueError("Unsupported model request option")
    return data


def provider_connection(provider: dict) -> dict:
    url = os.getenv(provider.get("base_url_env", ""), "").strip() or provider.get("default_base_url", "")
    key = os.getenv(provider.get("api_key_env", ""), "").strip()
    if provider.get("legacy_fallback"):
        url = url or settings.llm_base_url
        key = key or settings.llm_api_key or ""
    if provider.get("allow_no_key") and url and not key:
        key = "local"
    if url:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Provider base URL must be an HTTP URL without credentials")
    return {"base_url": url.rstrip("/"), "api_key": key}


def model_entry(model: str, kind: str) -> dict:
    data = catalog()
    if data:
        found = next((item for item in data["models"] if item["id"] == model and item["kind"] == kind), None)
        if found is None:
            raise ValueError("Selected model is not enabled on this server")
        return dict(found)
    if kind == "chat":
        return dict(next((item for item in chat_models() if item["id"] == model), {"id": model}))
    return {"id": model}


def connection_for(model: str, kind: str) -> dict:
    data = catalog()
    if data is None:
        return {"provider": "legacy", "api_model": model,
                "base_url": settings.llm_base_url, "api_key": settings.llm_api_key or ""}
    item = model_entry(model, kind)
    return {"provider": item["provider"], "api_model": item["api_model"],
            **provider_connection(data["providers"][item["provider"]])}


def catalog_models(kind: str) -> list[dict]:
    data = catalog()
    if data is None:
        return []
    result = []
    for item in data["models"]:
        if item["kind"] != kind:
            continue
        connection = provider_connection(data["providers"][item["provider"]])
        result.append({
            "id": item["id"], "label": item.get("label", item["id"]), "provider": item["provider"],
            "api_model": item["api_model"],
            "configured": bool(item.get("enabled", True) and not item["api_model"].startswith("REPLACE_")
                               and connection["base_url"] and connection["api_key"]),
            "supports_temperature": item.get("supports_temperature", True),
            "temperature_min": item.get("temperature_min", 0), "temperature_max": item.get("temperature_max", 2),
        })
    return result


def chat_models() -> list[dict]:
    if catalog_path():
        return catalog_models("chat")
    raw = os.getenv("RESEARCH_CHAT_MODELS")
    models = json.loads(raw) if raw else [{"id": settings.llm_model, "temperature_min": 0, "temperature_max": 2}]
    if not isinstance(models, list) or not models:
        raise ValueError("RESEARCH_CHAT_MODELS must be a nonempty JSON array")
    seen = set()
    for item in models:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] in seen:
            raise ValueError("Invalid chat model configuration")
        seen.add(item["id"])
        if not 0 <= item.get("temperature_min", 0) <= item.get("temperature_max", 2) <= 2:
            raise ValueError("Invalid model temperature range")
    return models


def embedding_models() -> list[str]:
    if catalog_path():
        return [item["id"] for item in catalog_models("embedding")]
    values = os.getenv("RESEARCH_EMBEDDING_MODELS") or settings.embedding_model
    return list(dict.fromkeys(item.strip() for item in values.split(",") if item.strip()))


def defaults() -> dict:
    return {
        "generation_model": os.getenv("RESEARCH_DEFAULT_GENERATION_MODEL") or settings.llm_model,
        "reviewer_model": os.getenv("RESEARCH_DEFAULT_REVIEWER_MODEL") or settings.llm_model,
        "embedding_model": os.getenv("RESEARCH_DEFAULT_EMBEDDING_MODEL") or settings.embedding_model,
        "temperature": settings.llm_temperature, "output_language": "auto", "retrieval_mode": "reuse",
    }


def resolve_options(request):
    default = defaults()
    models = {item["id"]: item for item in chat_models()}
    model = request.generation_model or default["generation_model"]
    reviewer = request.reviewer_model or default["reviewer_model"]
    embedding = request.embedding_model or default["embedding_model"]
    temperature = settings.llm_temperature if request.temperature is None else request.temperature
    if model not in models or reviewer not in models or embedding not in embedding_models():
        raise ValueError("Selected model is not enabled on this server")
    embeddings = {item["id"]: item for item in catalog_models("embedding")}
    if catalog_path() and any(not item.get("configured") for item in (models[model], models[reviewer], embeddings[embedding])):
        raise ValueError("Selected model provider is not configured")
    for name, value in ((model, temperature), (reviewer, 0.3)):
        option = models[name]
        if option.get("supports_temperature", True) and not option.get("temperature_min", 0) <= value <= option.get("temperature_max", 2):
            raise ValueError(f"Temperature is unsupported for {name}")
    return request.model_copy(update={
        "generation_model": model, "reviewer_model": reviewer, "embedding_model": embedding, "temperature": temperature,
    })


def temperature_parameter(model: str, value: float) -> dict:
    return {"temperature": value} if model_entry(model, "chat").get("supports_temperature", True) else {}


QWEN_REGIONS = {
    "cn-beijing", "cn-hongkong", "ap-southeast-1", "ap-northeast-1", "eu-central-1", "us-east-1",
}
QWEN_CLOUD_HOSTS = {f"{region}.maas.qwencloudapi.com" for region in QWEN_REGIONS}
QWEN_CHAT_HOSTS = {
    "dashscope.aliyuncs.com", "dashscope-intl.aliyuncs.com", "dashscope-us.aliyuncs.com",
    "cn-hongkong.dashscope.aliyuncs.com", "maas.qianwenaiapi.com",
} | QWEN_CLOUD_HOSTS


def _qwen_chat_host(host: str) -> bool:
    if host in QWEN_CHAT_HOSTS:
        return True
    prefix, suffix, remainder = host.partition(".maas.aliyuncs.com")
    workspace, separator, region = prefix.partition(".")
    return bool(suffix and not remainder and workspace and separator
                and workspace != "token-plan" and region in QWEN_REGIONS)


def chat_schema_profile(option: dict, connection: dict) -> str | None:
    """Select a supported Chat Completions format for the actual endpoint."""
    if not option.get("supports_json_schema"):
        return None
    endpoint = urlsplit(connection["base_url"])
    host = endpoint.hostname or ""
    provider = connection["provider"]
    path = endpoint.path.rstrip("/")
    known_host = {
        "openai": host == "api.openai.com",
        "qwen": _qwen_chat_host(host),
        "kimi": host in {"api.moonshot.cn", "api.moonshot.ai"},
    }.get(provider, False)
    if known_host:
        chat_path = "/compatible-mode/v1" if provider == "qwen" else "/v1"
        if endpoint.scheme != "https" or path != chat_path or endpoint.query or endpoint.fragment:
            return None
    elif option.get("json_schema_on_custom_endpoint") is not True:
        return None
    return "openai" if provider == "openai" else "json_schema"


def request_parameters(model: str, max_tokens: int | None) -> dict:
    option = model_entry(model, "chat")
    result = dict(option.get("request_options", {}))
    if option.get("supports_json_mode", True):
        result["response_format"] = {"type": "json_object"}
    result.pop("max_tokens", None)
    result.pop("max_completion_tokens", None)
    if max_tokens is not None:
        result[option.get("token_limit_parameter", "max_tokens")] = max_tokens
    return result


def public_options() -> dict:
    return {"chat_models": chat_models(), "embedding_models": embedding_models(),
            "embedding_options": catalog_models("embedding"), "defaults": defaults()}


def catalog_fingerprint() -> str:
    data = catalog()
    if data is None:
        return ""
    endpoints = {key: provider_connection(provider)["base_url"] for key, provider in data["providers"].items()}
    return json.dumps([data, endpoints], sort_keys=True)
