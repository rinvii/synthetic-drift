"""Versioned prompt templates."""

from __future__ import annotations

from .config import project_root


def load_prompt(name: str) -> str:
    path = project_root() / "prompts" / name
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt template: {path}")
    return path.read_text(encoding="utf-8")


def render_generate_prompt(*, template: str, context: str, question: str) -> str:
    return template.format(context=context.strip(), question=question.strip())
