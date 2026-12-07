"""Project owner-visible artifacts from durable checkpoints without inventing results."""

from app.models import LLMCallMetrics


def checkpoint_records(progress: list[dict]):
    for record in progress:
        yield record
        yield from checkpoint_records(record.get("children") or [])


def partial_result(job: dict) -> dict:
    artifacts = []
    calls = []
    completed = []
    evidence = None
    evaluation = None
    records = list(checkpoint_records(job.get("progress") or []))
    for index, record in enumerate(records):
        output = record.get("output")
        if not isinstance(output, dict):
            continue
        trace = output.get("trace")
        if isinstance(trace, dict):
            calls.append(LLMCallMetrics.model_validate(trace).model_dump(mode="json"))
        if output.get("error"):
            continue
        completed.append(record["name"])
        if record["name"].startswith(("tool:", "artifact:")):
            artifacts.append({"id": str(index), "stage": record["name"], "content": output})
        if record["name"] == "rag_retrieval":
            evidence = {key: output.get(key) for key in ("snapshot_id", "papers", "metadata")}
        if record["name"] == "literature_expansion":
            snapshot = output.get("snapshot", {})
            evidence = {key: snapshot.get(key) for key in ("snapshot_id", "papers", "metadata")}
            artifacts.append({"id": str(index), "stage": "artifact:literature_expansion",
                              "content": output.get("diagnostics", {})})
        # Only expose successful generation objects, never embedding arrays or internal rows.
        if trace and trace.get("operation") == "completion" and isinstance(output.get("output"), dict):
            artifacts.append({"id": str(index), "stage": record["name"], "content": output["output"]})
            if record["name"] == "evaluation":
                from app.rubric import evaluation_from_rubric_response

                try:
                    evaluation = evaluation_from_rubric_response(output["output"]).model_dump(mode="json")
                except (ValueError, TypeError):
                    pass
    return {
        "job_id": str(job["id"]), "status": job["status"], "error": job.get("error"),
        "topic": job.get("request", {}).get("topic", ""),
        "completed_stages": completed, "artifacts": artifacts, "llm_calls": calls,
        "total_tokens": sum(call.get("total_tokens") or 0 for call in calls),
        "usage_incomplete": (job.get("error") == "provider_outcome_unknown"
                             or any("output" not in record and not record.get("children") for record in records)
                             or any(call.get("total_tokens") is None for call in calls)),
        "evaluation_status": "completed" if evaluation else "unavailable",
        "evaluation": evaluation, "evidence": evidence,
    }
