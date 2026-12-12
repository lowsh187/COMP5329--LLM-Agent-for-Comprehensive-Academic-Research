"""Link report citation tokens to passages actually supplied to the author."""
import re

PAPER = re.compile(r"P[1-9]\d*")
PAPER_CITATION = re.compile(
    r"\[cite:(P[1-9]\d*)\]|\b((?!P(?:50|90|95|99)\b)P[1-9]\d*)\b", re.I,
)
CHUNK_CITATION = re.compile(r"\b[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}\b", re.I)
EXPLICIT_CHUNK_CITATION = re.compile(rf"\[cite:({CHUNK_CITATION.pattern})\]", re.I)


def citation_ids(text):
    return {(explicit or legacy).upper() for explicit, legacy in PAPER_CITATION.findall(text)}


def report_references(texts, rows, paper_count):
    cited = set()
    for text in filter(None, texts):
        cited.update(citation_ids(text))
        cited.update(token.upper() for token in CHUNK_CITATION.findall(text))
    bindings = {}
    for row in rows:
        token = row.get("id")
        if not isinstance(token, str):
            continue
        paper_id = row.get("paper_id") or token
        if not isinstance(paper_id, str) or not PAPER.fullmatch(paper_id) or int(paper_id[1:]) > paper_count:
            continue
        if row.get("paper_id") and not row.get("text"):
            continue
        excerpt = row.get("text") or row.get("abstract")
        if paper_id in cited and row.get("paper_id"):
            bindings.setdefault(paper_id, {"paper_id": paper_id})
        if token.upper() in cited:
            bindings[token] = {
                "paper_id": paper_id, "page": row.get("page"), "page_end": row.get("page_end"),
                "excerpt": excerpt[:600] if isinstance(excerpt, str) else None,
            }
    return bindings


def saved_report_references(result, progress):
    from app.partial_results import checkpoint_records

    rows = [
        row for record in checkpoint_records(progress)
        if record.get("name") in {"tool:read_papers", "tool:read_evidence", "tool:inspect_visual"}
        for row in (record.get("output") or {}).get("items", [])
    ]
    return report_references(
        (result.get(field) for field in ("proposal", "gap", "question", "hypothesis", "theoretical_mechanism", "methodology")),
        rows, len(result.get("papers") or []),
    )
