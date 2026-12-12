"""Project the persisted workflow history into an owner-visible operational log."""

import re

from app.partial_results import checkpoint_records


def log_code(value, default=None):
    if isinstance(value, str):
        # Free-form exception messages and validation payloads stay in their source records.
        code = value.split(" (", 1)[0]
        if re.fullmatch(r"[a-zA-Z0-9_:. -]{1,120}", code):
            return code
    return default


def finding_codes(values):
    return list(dict.fromkeys(
        value for value in values or [] if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{1,119}", value)
    ))


def validation_fields(values):
    return list(dict.fromkeys(
        value for value in values or []
        if isinstance(value, str) and re.fullmatch(r"(?:<root>|[a-zA-Z0-9_.]+): [a-z][a-z0-9_]{0,60}", value)
        and len(value) <= 160
    ))[:12]


def model_diagnostic(value):
    # These are stage-authored notes from designated fields, displayed as plain text.
    if isinstance(value, str):
        return " ".join(value.split())[:480] or None
    return None


def management_log(job):
    events = []
    records = list(checkpoint_records(job.get("progress") or []))

    def emit(stage, severity, code, **details):
        events.append({"sequence": len(events) + 1, "stage": stage, "severity": severity,
                       "code": code, **{key: value for key, value in details.items() if value is not None}})

    for index, record in enumerate(records):
        name = log_code(record.get("name"), "unknown_stage")
        output = record.get("output")
        if not isinstance(output, dict):
            if "output" not in record:
                emit(name, "info", "checkpoint_pending")
            continue
        if name == "artifact:stage_event":
            emit(log_code(output.get("stage"), "unknown_stage"),
                 log_code(output.get("severity"), "warning"), log_code(output.get("code"), "stage_event"),
                 action=log_code(output.get("action")), outcome=log_code(output.get("outcome")),
                 occurred_at=output.get("occurred_at"),
                 model_reason=model_diagnostic(output.get("model_reason")),
                 fields=[code for value in output.get("fields", []) if (code := log_code(value))])
            continue
        trace = output.get("trace")
        if isinstance(trace, dict):
            fault = log_code(trace.get("response_error")) or log_code(trace.get("error_type")) or log_code(output.get("error"))
            emit(name, "error" if fault else "info", fault or "model_call_completed",
                 provider=log_code(trace.get("provider")), model=log_code(trace.get("model")),
                 http_status=trace.get("http_status"), total_tokens=trace.get("total_tokens"),
                 response_json_type=log_code(trace.get("response_json_type")) if fault else None,
                 fields=validation_fields(trace.get("response_validation_issues")) or None)
            continue
        if name.endswith("_unavailable") and index + 1 < len(records) and records[index + 1]["name"] == "artifact:stage_event":
            continue
        status = log_code(output.get("status"))
        issue = log_code(output.get("response_error")) or log_code(output.get("error")) or log_code(output.get("reason"))
        if name == "artifact:planning_stop":
            emit(name, "warning", issue or log_code(output.get("stop_reason"), "planning_stopped"))
        elif name == "artifact:agent_manifest":
            delivery = log_code(output.get("delivery_status"))
            quality = output.get("report_quality") or {}
            emit(name, "warning" if delivery and delivery != "ready" else "info", delivery or "delivery_saved",
                 fields=finding_codes(quality.get("warnings")) or None)
        elif name.endswith(("_unavailable", "_skipped", "_adjusted", "_rejected")) or status in {
            "blocked", "unavailable", "invalid", "invalid_action", "error", "failed", "rejected", "fallback", "redirected",
        } or output.get("error"):
            if (name == "tool:expand_literature" and status == "blocked"
                and "Expansion disabled or one-round limit reached." in (output.get("warnings") or [])):
                issue = "external_expansion_blocked"
            fields = finding_codes(output.get("warnings")) or None
            emit(name, "warning", issue or status or "stage_degraded", fields=fields)
        else:
            emit(name, "info", "checkpoint_completed")

    if job.get("error"):
        emit("job", "error", log_code(job["error"], "job_failed"))
    return {"id": str(job["id"]), "status": job["status"], "updated_at": job.get("updated_at"), "events": events}
