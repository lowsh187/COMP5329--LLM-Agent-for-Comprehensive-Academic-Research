"""Load reviewed, versioned research procedures from the application package."""

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "skills"
SKILLS = {"literature-research", "evidence-grounding", "research-design", "critical-review", "research-reporting"}


def load_skills(names: list[str]) -> tuple[str, dict[str, str]]:
    if not set(names) <= SKILLS:
        raise ValueError("Unknown research skill")
    texts, versions = [], {}
    for name in dict.fromkeys(names):
        content = (ROOT / name / "SKILL.md").read_text(encoding="utf-8")
        versions[name] = hashlib.sha256(content.encode()).hexdigest()
        texts.append(content)
    return "\n\n".join(texts), versions
