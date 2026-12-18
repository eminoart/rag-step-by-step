"""6장 answer_metrics.py: 지표마다 해당 문항, 비율, 세 칸 라벨, 규칙."""

import pytest

from ragkit.eval.answer_metrics import (
    ALL, NONE, NOT_APPLICABLE, SOME, Grade, evidence_covered,
    faith_label, interval, paired_values, scores, share, share_label,
    values,
)
from ragkit.eval.evalset import EvalItem, Evidence
from ragkit.eval.judge import Check
from ragkit.pipeline import Chunk


def checks(*flags):
    return [Check(f"주장{n}", f, "") for n, f in enumerate(flags)]


def test_share_and_labels():
    assert share(checks(True, False, True, True)) == 0.75
    assert share([]) is None
    assert [share_label(x) for x in (1.0, 0.5, 0.0, None)] == [
        ALL, SOME, NONE, NOT_APPLICABLE]
    assert faith_label(Grade("a", True, True)) == NOT_APPLICABLE


def test_refused_answerable_is_wrong_and_wrong_refusal():
    s = scores(Grade("a", True, refused=True))
    assert s == {"wrong_refuse": 1.0, "correct": 0.0}


def test_unanswerable_counts_only_refusal_unless_it_answered():
    assert scores(Grade("n", False, refused=True)) == {"refuse_no": 1.0}
    answered = Grade("n", False, False, claims=checks(False))
    assert scores(answered) == {"refuse_no": 0.0, "faithful": 0.0}


def test_answered_item_has_all_answer_metrics():
    g = Grade("a", True, False, "맞음", "r", checks(True, False),
              checks(True), cite_rule=0.5)
    assert scores(g) == {"wrong_refuse": 0.0, "correct": 1.0,
                         "faithful": 0.5, "cite_llm": 1.0,
                         "cite_rule": 0.5}


def test_interval_and_pairs_skip_missing_items():
    a = [Grade("1", True, False, "맞음"), Grade("2", True, True)]
    b = [Grade("1", True, False, "틀림"), Grade("2", True, False, "맞음")]
    assert values(a, "correct") == [1.0, 0.0]
    assert interval(a, "faithful") is None
    assert paired_values(a, b, "correct") == ([1.0, 0.0], [0.0, 1.0])


def test_evidence_covered_uses_chapter4_overlap_rule():
    span = Evidence("reg-01", 100, 200, "x" * 100)
    item = EvalItem("q", "질문", "답", [span], True, {"type": "사실"})
    inside = Chunk("reg-01", 80, 300, "")
    other = Chunk("reg-02", 100, 200, "")
    chunks = [inside, other]
    assert evidence_covered([inside], item, chunks) == 1.0
    assert evidence_covered([other], item, chunks) == 0.0
    assert evidence_covered([], item, chunks) == 0.0
    half = Chunk("reg-01", 160, 400, "")  # 구간 40자만 겹침 < 50
    assert evidence_covered([half], item, [half]) == pytest.approx(0.0)
