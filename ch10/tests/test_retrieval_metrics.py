"""검색 지표를 작은 예로 손 계산과 맞춰 본다(4장)."""

import math

import pytest

from ragkit.eval.evalset import Evidence
from ragkit.eval.retrieval_metrics import (
    alternatives, coverage, covers, doc_hit_at_k, hit_at_k, mrr_at_k,
    ndcg_at_k, overlap, recall_at_k, score_item, score_spans,
)
from ragkit.pipeline import Chunk


def chunk(doc, start, end):
    return Chunk(doc, start, end, "")


def span(doc, start, end, group=None):
    return Evidence(doc, start, end, "", group)


def test_overlap_same_doc_only():
    assert overlap(chunk("a", 0, 500), span("a", 400, 600)) == 100
    assert overlap(chunk("b", 0, 500), span("a", 400, 600)) == 0


def test_covers_half_of_shorter():
    s = span("a", 450, 550)  # 100자 구간
    assert covers(chunk("a", 0, 500), s)  # 50자 = 50% → 정답
    assert not covers(chunk("a", 0, 499), s)  # 49자
    assert covers(chunk("a", 0, 451), s, min_cover=0)  # 1자 기준


def test_long_span_needs_half_of_chunk():
    long = span("a", 0, 1000)  # 청크보다 긴 구간
    assert covers(chunk("a", 800, 1100), long)  # 청크 300자 중 200자
    assert not covers(chunk("a", 900, 1200), long)  # 100자뿐


def test_recall_counts_spans_not_chunks():
    covered = [{0}, {0}, set(), {1}]
    assert recall_at_k(covered, 2, 1) == 0.5
    assert recall_at_k(covered, 2, 3) == 0.5  # 같은 구간을 두 번 덮음
    assert recall_at_k(covered, 2, 4) == 1.0


def test_hit_needs_only_one_span():
    """근거가 둘이어도 1위가 하나를 덮으면 Hit@1 = 1(Recall@1은 0.5)."""
    covered = [{0}, set(), {1}]
    assert hit_at_k(covered, 1) == 1.0
    assert recall_at_k(covered, 2, 1) == 0.5
    assert hit_at_k([set(), {0}], 1) == 0.0
    assert hit_at_k([set(), {0}], 2) == 1.0


def test_mrr_first_hit():
    assert mrr_at_k([set(), set(), {0}], 10) == pytest.approx(1 / 3)
    assert mrr_at_k([set()] * 10 + [{0}], 10) == 0.0


def test_ndcg_matches_formula():
    covered = [set(), {0}, set(), {0}]
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(covered, 2, 10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k([{0}, {0}], 2, 10) == pytest.approx(1.0)


def test_ndcg_same_as_sklearn_formula():
    """scikit-learn ndcg_score와 같은 할인식(1/log2(i+1))인지 숫자로."""
    rels = [1, 0, 1, 1, 0]
    covered = [{0} if r else set() for r in rels]
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    ideal = sum(1 / math.log2(i + 2) for i in range(3))
    assert ndcg_at_k(covered, 3, 10) == pytest.approx(dcg / ideal)


def test_score_item_and_doc_hit():
    ranked = [chunk("b", 0, 500), chunk("a", 400, 900)]
    spans = [span("a", 450, 550), span("c", 0, 50)]
    every = ranked + [chunk("a", 0, 500), chunk("c", 0, 500)]
    assert coverage(ranked, spans) == [set(), {0}]
    scores = score_item(ranked, spans, every)
    assert scores["recall@1"] == 0 and scores["recall@3"] == 0.5
    assert scores["hit@1"] == 0 and scores["hit@3"] == 1
    assert scores["mrr@10"] == 0.5
    assert doc_hit_at_k(ranked, spans, 5) == 1.0
    # 정답 청크는 전체 3개(a 0–500, a 400–900, c 0–500)
    idcg = sum(1 / math.log2(r + 1) for r in (1, 2, 3))
    assert scores["ndcg@10"] == pytest.approx((1 / math.log2(3)) / idcg)


def test_alternatives_pick_one_per_group():
    a, b = span("a", 0, 50), span("b", 0, 50, "g1")
    c = span("c", 0, 50, "g1")
    assert alternatives([a]) == [[a]]  # group 없음: 조합 하나(그대로)
    assert alternatives([a, b, c]) == [[a, b], [a, c]]


def test_alternative_evidence_counts_once():
    """같은 답이 두 문서에: reg는 4위, faq는 1위로 찾음."""
    ranked = [chunk("faq", 0, 500), chunk("x", 0, 500),
              chunk("y", 0, 500), chunk("reg", 0, 500)]
    every = ranked + [chunk("z", 0, 500)]
    both = [span("reg", 100, 150), span("faq", 100, 150)]
    alt = [span("reg", 100, 150, "g1"), span("faq", 100, 150, "g1")]
    plain = score_item(ranked, both, every)  # 둘 다 찾아야 하는 근거
    assert plain["recall@1"] == 0.5 and plain["recall@5"] == 1.0
    assert plain["hit@1"] == 1.0  # Hit은 근거 하나만 덮어도 1
    scores = score_item(ranked, alt, every)  # 어느 하나만 찾으면 됨
    assert scores["recall@1"] == 1.0 and scores["hit@1"] == 1.0
    assert scores["mrr@10"] == 1.0
    assert scores["ndcg@10"] == pytest.approx(1.0)
    assert scores["doc@5"] == 1.0
    reg_only = score_item(ranked, alt[:1], every)  # 대안이 없을 때
    assert reg_only["recall@1"] == 0 and reg_only["mrr@10"] == 0.25
    assert reg_only["hit@1"] == 0 and reg_only["hit@5"] == 1


def test_no_group_scores_unchanged():
    ranked = [chunk("b", 0, 500), chunk("a", 400, 900)]
    spans = [span("a", 450, 550), span("c", 0, 50)]
    every = ranked + [chunk("a", 0, 500), chunk("c", 0, 500)]
    ks = (1, 3, 5, 10)
    assert score_item(ranked, spans, every) == score_spans(
        ranked, spans, every, ks, 0.5)
