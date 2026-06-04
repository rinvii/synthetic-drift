from synthetic_drift.metrics import (
    bootstrap_ci,
    gold_url_in_top_k,
    is_abstain,
    normalize_document_url,
    summarize_val_rows,
)


def test_normalize_document_url_amp() -> None:
    a = "https://en.wikipedia.org//w/index.php?title=Foo&amp;oldid=1"
    b = "https://en.wikipedia.org//w/index.php?title=Foo&oldid=1"
    assert normalize_document_url(a) == normalize_document_url(b)


def test_is_abstain() -> None:
    assert is_abstain("UNKNOWN")
    assert is_abstain("The context does not state the answer.")
    assert not is_abstain("April 1917")


def test_gold_url_normalized_match() -> None:
    hits = [{"record_id": "s1"}]
    urls = {"s1": "https://x.org?title=A&amp;oldid=2"}
    gold = "https://x.org?title=A&oldid=2"
    assert gold_url_in_top_k(hits, urls, gold) == 1.0


def test_summarize_val_rows_includes_ci_and_abstain() -> None:
    rows = [
        {"token_f1": 1.0, "exact_match": 1.0, "cosine": 0.9, "gold_in_pred": 1.0,
         "gold_url_in_top_k": 1.0, "pred": "x", "chunk_has_gold_span": 1.0,
         "seed_in_top_k": 5, "synthetic_in_top_k": 0, "top_k_used": 8},
        {"token_f1": 0.0, "exact_match": 0.0, "cosine": 0.5, "gold_in_pred": 0.0,
         "gold_url_in_top_k": 0.0, "pred": "UNKNOWN", "chunk_has_gold_span": 0.0,
         "seed_in_top_k": 3, "synthetic_in_top_k": 2, "top_k_used": 8},
    ]
    agg = summarize_val_rows(rows)
    assert agg["abstain_rate"] == 0.5
    assert agg["f1_ci_low"] <= agg["mean_token_f1"] <= agg["f1_ci_high"]
    assert agg["mean_token_f1_when_gold_url"] == 1.0


def test_bootstrap_ci_single_value() -> None:
    lo, hi = bootstrap_ci([0.42])
    assert lo == hi == 0.42
