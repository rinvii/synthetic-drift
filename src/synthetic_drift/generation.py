"""Normalize LLM answers for short-phrase NQ scoring."""

from __future__ import annotations

import re

# Preamble / refusal patterns (lowercased substring match).
_REFUSAL_MARKERS = (
    "unknown",
    "does not state",
    "does not mention",
    "does not contain",
    "do not contain",
    "do not state",
    "cannot be determined",
    "can't be determined",
    "no information",
    "provided context",
    "provided text",
    "text snippets",
    "context does not",
    "the provided texts",
    "unable to answer",
    "unable to determine",
    "i am sorry",
    "i'm sorry",
    "i don't know",
    "i do not know",
    "i do not have",
    "do not have information",
    "i need more context",
    "need more context",
    "cannot answer",
    "not enough information",
    "not in the context",
    "not in the provided",
)

_MAX_ANSWER_CHARS = 200


def _first_line(text: str) -> str:
    for line in text.replace("\r\n", "\n").split("\n"):
        line = line.strip()
        if line:
            return line
    return ""


def _strip_answer_label(text: str) -> str:
    text = text.strip()
    match = re.match(r"(?i)^answer\s*:\s*(.*)$", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def _answer_label_line(text: str) -> str | None:
    labeled: list[str] = []
    for line in text.replace("\r\n", "\n").split("\n"):
        match = re.match(r"(?i)^\s*(?:\*\*)?answer(?:\*\*)?\s*:\s*(.+?)\s*$", line)
        if match:
            labeled.append(match.group(1).strip().strip("*").strip())
    return labeled[-1] if labeled else None


def _looks_like_refusal(text: str) -> bool:
    lower = text.lower().strip()
    if not lower:
        return True
    if lower in ("unknown", "n/a", "na"):
        return True
    if lower.startswith("unknown"):
        return True
    return any(marker in lower for marker in _REFUSAL_MARKERS)


def normalize_generated_answer(raw: str) -> str:
    """Trim preambles; map clear refusals to UNKNOWN. Keep factual short answers intact."""
    text = _answer_label_line(raw) or _strip_answer_label(raw.strip())
    line = _first_line(text)
    if not line:
        return "UNKNOWN"
    if _looks_like_refusal(line):
        return "UNKNOWN"
    if len(line) > _MAX_ANSWER_CHARS:
        if _looks_like_refusal(line[:240]):
            return "UNKNOWN"
        line = line[:_MAX_ANSWER_CHARS].rsplit(" ", 1)[0].strip() or line[:_MAX_ANSWER_CHARS].strip()
    return line
