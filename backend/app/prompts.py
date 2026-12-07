from pathlib import Path

from app.models import Paper

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPT_DIR / name).read_text(encoding="utf-8")


def format_papers_context(papers: dict[str, Paper]) -> str:
    blocks = []
    for paper_id, paper in papers.items():
        authors = ", ".join(paper.authors or ["Unknown author"])
        blocks.append(
            "\n".join(
                [
                    f"{paper_id}: {paper.title}",
                    f"Source: {paper.source}",
                    f"Authors: {authors}",
                    f"Published: {paper.published or 'Unknown date'}",
                    f"URL: {paper.url}",
                    f"Abstract: {paper.abstract}",
                ]
            )
        )
    return "\n\n".join(blocks)
