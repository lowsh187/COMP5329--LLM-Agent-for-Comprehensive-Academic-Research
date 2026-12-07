"""Derive wire-format constraints from the explicit JSON example in a stage prompt."""

import json
import re


def example_schema(value):
    if isinstance(value, dict) and value:
        return {"type": "object", "properties": {key: example_schema(item) for key, item in value.items()},
                "required": list(value), "additionalProperties": False}
    if isinstance(value, list) and value:
        return {"type": "array", "items": example_schema(value[0])}
    if isinstance(value, str):
        return {"type": "string"}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if type(value) in (int, float):
        return {"type": "number"}
    raise ValueError("No explicit schema example")


def stage_schema(prompt, stage):
    if stage.startswith("agent_"):
        # Agent payloads contain untrusted source text. Their schemas come from local models.
        return None
    if stage in {"query_translation", "targeted_retrieval_query"}:
        return example_schema({"query": ""})
    if stage == "independent_final_review":
        return example_schema({"criterion_scores": [{"criterion": "", "score": 0, "justification": "",
                                                     "major_weaknesses": [""], "next_band_requirements": [""]}]})
    markers = list(re.finditer(r"Return\s+(?:valid\s+)?JSON\b", prompt, re.I))
    if not markers:
        return None
    suffix = prompt[markers[-1].end():]
    start = suffix.find("{")
    if start < 0:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(suffix[start:])
        return example_schema(value) if isinstance(value, dict) else None
    except (ValueError, TypeError):
        return None


def matches_schema(value, schema):
    kind = schema["type"]
    if kind == "object":
        return (isinstance(value, dict) and set(value) == set(schema["properties"])
                and all(matches_schema(value[key], sub) for key, sub in schema["properties"].items()))
    if kind == "array":
        return isinstance(value, list) and all(matches_schema(item, schema["items"]) for item in value)
    if kind == "number":
        return type(value) in (int, float)
    if kind == "boolean":
        return isinstance(value, bool)
    return isinstance(value, str)
