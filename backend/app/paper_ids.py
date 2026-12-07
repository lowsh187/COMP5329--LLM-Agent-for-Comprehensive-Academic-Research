import re
from urllib.parse import unquote, urlsplit


def normalize_doi(value: str) -> str | None:
    value = value.strip()
    if re.match(r"^https?://(?:dx\.)?doi\.org/", value, flags=re.IGNORECASE):
        value = unquote(urlsplit(value).path.lstrip("/"))
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE).lower()
    return value if re.fullmatch(r"10\.\d{4,9}/\S+", value) else None


def normalize_arxiv_id(value: str) -> str | None:
    value = value.strip()
    if re.match(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/", value, flags=re.IGNORECASE):
        value = urlsplit(value).path.split("/", 2)[2]
    value = re.sub(r"^arxiv:\s*", "", value, flags=re.IGNORECASE).lower()
    match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?(?:\.pdf)?", value)
    return match.group(1) if match else None
