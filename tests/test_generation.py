from synthetic_drift.generation import normalize_generated_answer
from synthetic_drift.metrics import is_abstain


def test_normalize_short_answer() -> None:
    assert normalize_generated_answer("April 1917") == "April 1917"
    assert normalize_generated_answer("Answer: Buffalo Bill\nextra") == "Buffalo Bill"


def test_normalize_prefers_labeled_answer_line() -> None:
    raw = "Based on the text, the answer is Buffalo Bill.\n\n**Answer:** Buffalo Bill"
    assert normalize_generated_answer(raw) == "Buffalo Bill"


def test_normalize_unknown() -> None:
    assert normalize_generated_answer("UNKNOWN") == "UNKNOWN"
    assert normalize_generated_answer("unknown.") == "UNKNOWN"


def test_normalize_refusal_preamble() -> None:
    raw = "The provided texts discuss various historical topics and do not mention X."
    assert normalize_generated_answer(raw) == "UNKNOWN"
    assert is_abstain(normalize_generated_answer(raw))


def test_normalize_apology_refusal() -> None:
    raw = "I am sorry, but the provided text snippets do not contain information regarding foo."
    assert normalize_generated_answer(raw) == "UNKNOWN"


def test_normalize_keeps_factual_sentence() -> None:
    raw = "By subtracting Above-the-line deduction from gross income."
    assert "subtracting" in normalize_generated_answer(raw).lower()
