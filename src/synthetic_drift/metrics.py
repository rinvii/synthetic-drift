"""QA scoring metrics."""

from __future__ import annotations

import math
import random
import re
from html import unescape
from urllib.parse import unquote

_TOKEN_RE = re.compile(r"\b\w+\b", re.UNICODE)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_ABSTAIN_PHRASES = (
    "unknown",
    "does not state",
    "does not mention",
    "does not contain",
    "do not state",
    "do not mention",
    "not state",
    "not mention",
    "cannot be determined",
    "can't be determined",
    "no information",
    "provided context",
    "provided text",
    "text snippets",
    "context does not",
    "unable to",
    "i am sorry",
    "i need more context",
    "need more context",
    "i don't know",
    "not provided",
    "not specify",
    "not contain",
    "cannot answer",
)


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def normalize_answer(text: str) -> str:
    text = text.lower().strip()
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = _tokens(pred)
    ref_tokens = _tokens(ref)
    if not pred_tokens or not ref_tokens:
        return 0.0
    ref_count: dict[str, int] = {}
    for token in ref_tokens:
        ref_count[token] = ref_count.get(token, 0) + 1
    common = 0
    for token in pred_tokens:
        if ref_count.get(token, 0) > 0:
            common += 1
            ref_count[token] -= 1
    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(pred: str, ref: str) -> float:
    return 1.0 if normalize_answer(pred) == normalize_answer(ref) else 0.0


def gold_in_pred(pred: str, ref: str) -> float:
    """1.0 if normalized gold appears as substring in normalized prediction."""
    gold = normalize_answer(ref)
    if not gold:
        return 0.0
    return 1.0 if gold in normalize_answer(pred) else 0.0


def normalize_document_url(url: str) -> str:
    """Normalize NQ Wikipedia URLs for consistent gold-page matching."""
    if not url:
        return ""
    u = unescape(unquote(url.strip()))
    u = u.replace("&amp;", "&")
    if u.endswith("/") and "wikipedia.org" in u:
        u = u.rstrip("/")
    return u


def gold_url_in_top_k(
    hits: list[dict],
    record_urls: dict[str, str],
    gold_url: str,
) -> float:
    """1.0 if any retrieved chunk came from the question's NQ document_url."""
    target = normalize_document_url(gold_url)
    if not target:
        return 0.0
    for hit in hits:
        url = normalize_document_url(record_urls.get(hit.get("record_id", ""), ""))
        if url == target:
            return 1.0
    return 0.0


def is_abstain(pred: str) -> bool:
    p = normalize_answer(pred)
    if not p or p == "unknown":
        return True
    return any(phrase in p for phrase in _ABSTAIN_PHRASES)


def gold_span_in_context(gold: str, context: str) -> float:
    """1.0 if normalized gold appears in normalized retrieved context."""
    g = normalize_answer(gold)
    c = normalize_answer(context)
    if not g or not c:
        return 0.0
    return 1.0 if g in c else 0.0


def bootstrap_ci(
    values: list[float],
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean."""
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return values[0], values[0]
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_samples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int((alpha / 2) * n_samples)
    hi_idx = int((1 - alpha / 2) * n_samples) - 1
    hi_idx = min(hi_idx, n_samples - 1)
    return means[lo_idx], means[hi_idx]


def summarize_val_rows(row_outs: list[dict], *, bootstrap_samples: int = 1000) -> dict[str, float]:
    """Aggregate per-question val rows into checkpoint summary metrics."""
    if not row_outs:
        return {}

    f1_scores = [float(r["token_f1"]) for r in row_outs]
    url_hits = [r for r in row_outs if float(r.get("gold_url_in_top_k", 0)) >= 0.5]
    f1_when_url = [float(r["token_f1"]) for r in url_hits]

    ci_lo, ci_hi = bootstrap_ci(f1_scores, n_samples=bootstrap_samples)
    ci_lo_u, ci_hi_u = (
        bootstrap_ci(f1_when_url, n_samples=bootstrap_samples)
        if f1_when_url
        else (0.0, 0.0)
    )

    return {
        "mean_token_f1": sum(f1_scores) / len(f1_scores),
        "mean_exact_match": sum(float(r["exact_match"]) for r in row_outs) / len(row_outs),
        "mean_cosine": sum(float(r["cosine"]) for r in row_outs) / len(row_outs),
        "mean_gold_in_pred": sum(float(r["gold_in_pred"]) for r in row_outs) / len(row_outs),
        "mean_gold_url_in_top_k": sum(float(r["gold_url_in_top_k"]) for r in row_outs) / len(row_outs),
        "abstain_rate": sum(1 for r in row_outs if is_abstain(str(r.get("pred", "")))) / len(row_outs),
        "mean_token_f1_when_gold_url": (
            sum(f1_when_url) / len(f1_when_url) if f1_when_url else 0.0
        ),
        "n_gold_url_in_top_k": float(len(url_hits)),
        "mean_chunk_has_gold_span": sum(float(r.get("chunk_has_gold_span", 0)) for r in row_outs)
        / len(row_outs),
        "mean_seed_in_top_k": sum(float(r.get("seed_in_top_k", 0)) for r in row_outs) / len(row_outs),
        "mean_synthetic_in_top_k": sum(float(r.get("synthetic_in_top_k", 0)) for r in row_outs)
        / len(row_outs),
        "mean_seed_share_top_k": sum(
            float(r.get("seed_in_top_k", 0))
            / max(float(r.get("top_k_used", 1)), 1.0)
            for r in row_outs
        )
        / len(row_outs),
        "f1_ci_low": ci_lo,
        "f1_ci_high": ci_hi,
        "f1_when_gold_url_ci_low": ci_lo_u,
        "f1_when_gold_url_ci_high": ci_hi_u,
    }


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)
