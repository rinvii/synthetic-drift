"""Unit tests for QA metrics — expected pass and fail cases."""

import pytest

from synthetic_drift.metrics import (
    cosine_similarity,
    exact_match,
    gold_in_pred,
    gold_url_in_top_k,
    normalize_answer,
    token_f1,
)


# --- token_f1 ---


def test_token_f1_perfect_match() -> None:
    assert token_f1("159", "159") == 1.0
    assert token_f1("Mount Ossa", "Mount Ossa") == 1.0


def test_token_f1_disjoint() -> None:
    assert token_f1("London", "Paris") == 0.0
    assert token_f1("context does not mention episodes", "3") == 0.0


def test_token_f1_partial_overlap() -> None:
    # Extra words around gold (Mumbai-style)
    f1 = token_f1("renamed in 1995", "1995")
    assert 0.0 < f1 < 1.0
    assert f1 == pytest.approx(0.5, rel=1e-3)

    # Pred contains gold tokens but not full string match
    assert token_f1("the Eiffel Tower in Paris", "Paris") == pytest.approx(1 / 3, rel=1e-3)


def test_token_f1_abbreviation_mismatch() -> None:
    # Same entity, different surface form — F1 penalizes, not exact
    f1 = token_f1("Cyanea capillata", "C. capillata")
    assert 0.0 < f1 < 1.0


def test_token_f1_empty() -> None:
    assert token_f1("", "gold") == 0.0
    assert token_f1("pred", "") == 0.0


# --- exact_match ---


def test_exact_match_normalized() -> None:
    assert exact_match("The Paris", "paris") == 1.0
    assert exact_match("London", "Paris") == 0.0


def test_exact_match_not_fooled_by_substring() -> None:
    assert exact_match("renamed in 1995", "1995") == 0.0


# --- gold_in_pred ---


def test_gold_in_pred() -> None:
    assert gold_in_pred("The capital is Paris.", "Paris") == 1.0
    assert gold_in_pred("London", "Paris") == 0.0


def test_gold_in_pred_superset_answer() -> None:
    # Netherlands-style: pred names more than gold string
    pred = "King Willem - Alexander and Queen Máxima"
    gold = "King Willem-Alexander"
    assert gold_in_pred(pred, gold) == 0.0
    assert token_f1(pred, gold) > 0.0


# --- gold_url_in_top_k ---


def test_gold_url_in_top_k() -> None:
    urls = {"seed_1": "http://wiki/a", "synth_1": "http://wiki/b"}
    hits = [{"record_id": "synth_1", "kind": "synthetic"}]
    assert gold_url_in_top_k(hits, urls, "http://wiki/a") == 0.0
    hits = [{"record_id": "seed_1", "kind": "seed"}]
    assert gold_url_in_top_k(hits, urls, "http://wiki/a") == 1.0


def test_gold_url_in_top_k_second_hit() -> None:
    urls = {"a": "http://wiki/target", "b": "http://wiki/other"}
    hits = [{"record_id": "b"}, {"record_id": "a"}]
    assert gold_url_in_top_k(hits, urls, "http://wiki/target") == 1.0


def test_gold_url_in_top_k_empty_gold_url() -> None:
    assert gold_url_in_top_k([{"record_id": "a"}], {"a": "http://x"}, "") == 0.0


def test_gold_url_requires_exact_url_string() -> None:
    urls = {"seed_1": "http://wiki/a?oldid=1"}
    hits = [{"record_id": "seed_1"}]
    assert gold_url_in_top_k(hits, urls, "http://wiki/a?oldid=2") == 0.0


# --- cosine_similarity ---


def test_cosine_identical() -> None:
    v = [1.0, 0.0, 0.5]
    assert cosine_similarity(v, v) == pytest.approx(1.0, rel=1e-6)


def test_cosine_orthogonal() -> None:
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0, abs=1e-6)


def test_cosine_empty_or_mismatched() -> None:
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


# --- normalize_answer ---


def test_normalize_strips_articles() -> None:
    assert normalize_answer("The Paris") == "paris"
