import unittest
from pathlib import Path

from app.response_schema import matches_schema, stage_schema


class ResponseSchemaTest(unittest.TestCase):
    def test_cluster_fields_and_types_are_strict(self):
        for stage in ("query_translation", "targeted_retrieval_query"):
            self.assertTrue(matches_schema({"query":"English literature query"},stage_schema("No JSON example",stage)))
        prompt = 'Return JSON exactly in this structure: {"theme":"Name","summary":"Summary","limitations":"Limits","gap_relevance":"Gap"}'
        schema = stage_schema(prompt, "literature_cluster_summary")
        valid = {key: "text" for key in ("theme", "summary", "limitations", "gap_relevance")}
        self.assertTrue(matches_schema(valid, schema))
        self.assertFalse(matches_schema([valid], schema))
        self.assertFalse(matches_schema({"theme": "text"}, schema))
        self.assertFalse(matches_schema({**valid, "summary": []}, schema))
        self.assertFalse(matches_schema({**valid, "unexpected": "text"}, schema))

    def test_templates_preserve_nested_objects_lists_and_booleans(self):
        root = Path(__file__).resolve().parent.parent / "prompts"
        for filename, key, kind in (
            ("evidence_notes.txt", "evidence_notes", "array"),
            ("literature_summary.txt", "summary", "string"),
            ("research_problem_blueprint.txt", "research_problem_blueprint", "object"),
            ("blueprint_compliance_check.txt", "blueprint_compliance_check", "object"),
            ("revision_verification.txt", "required_content_preserved", "boolean"),
            ("specialty_review.txt", "edits", "array"),
        ):
            prompt = (root / filename).read_text(encoding="utf-8").replace("{{", "{").replace("}}", "}")
            schema = stage_schema(prompt, key)
            self.assertEqual(schema["properties"][key]["type"], kind)
            self.assertFalse(schema["additionalProperties"])
        self.assertIsNone(stage_schema("No JSON example supplied", "unknown"))
