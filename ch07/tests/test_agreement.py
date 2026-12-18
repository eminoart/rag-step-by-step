"""6장 agreement.py: 일치율·코언 카파(직접 구현)·부트스트랩 구간.

기대값은 손으로 셈(아래 주석). scikit-learn 1.10.0 cohen_kappa_score로도
같은 값이 나온다(README '검산', 기본 설치에는 sklearn이 없음).
"""

import math

import pytest

from ragkit.eval.agreement import (
    agreement_rate, cohen_kappa, compare, confusion, kappa_ci,
)

# 10건: A 맞음 7·틀림 3, B 맞음 6·틀림 4, 일치 9건
A = ["맞음"] * 7 + ["틀림"] * 3
B = ["맞음"] * 6 + ["틀림"] * 4


def test_rate_and_kappa_by_hand():
    # p_o = 9/10, p_e = 0.7·0.6 + 0.3·0.4 = 0.54
    # κ = (0.9 − 0.54) / (1 − 0.54) = 0.7826…
    assert agreement_rate(A, B) == pytest.approx(0.9)
    assert cohen_kappa(A, B) == pytest.approx(0.36 / 0.46)


def test_kappa_three_labels():
    a = ["모두", "모두", "일부", "아님", "일부", "모두"]
    b = ["모두", "일부", "일부", "아님", "아님", "모두"]
    # p_o = 4/6, p_e = (3·2 + 2·2 + 1·2)/36 = 12/36
    assert cohen_kappa(a, b) == pytest.approx((4 / 6 - 1 / 3) / (2 / 3))


def test_high_rate_can_have_low_kappa():
    """한쪽 라벨이 몰리면 일치율 0.8인데 카파는 0 아래."""
    a = ["맞음"] * 9 + ["틀림"]
    b = ["맞음"] * 8 + ["틀림", "맞음"]
    assert agreement_rate(a, b) == pytest.approx(0.8)
    assert cohen_kappa(a, b) < 0
    same = ["맞음"] * 9 + ["틀림"]
    assert cohen_kappa(same, same) == pytest.approx(1.0)


def test_kappa_undefined_when_everyone_says_the_same():
    assert math.isnan(cohen_kappa(["맞음"] * 5, ["맞음"] * 5))


def test_kappa_interval_is_reproducible_and_brackets():
    one, two = kappa_ci(A, B), kappa_ci(A, B)
    assert one == two
    assert one.low <= one.mean <= one.high
    assert -1 <= one.low and one.high <= 1


def test_compare_bundles_rate_and_kappa():
    found = compare(A, B)
    assert found.n == 10
    assert found.rate.mean == pytest.approx(0.9)
    assert found.kappa.mean == pytest.approx(0.36 / 0.46)
    with pytest.raises(ValueError):
        compare(A, B[:3])


def test_confusion_rows_are_first_rater():
    table = confusion(A, B, ("맞음", "틀림"))
    assert table == [[6, 1], [0, 3]]
