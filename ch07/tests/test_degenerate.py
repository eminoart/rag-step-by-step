"""6장 10단계: κ가 퇴화하면 판단 보류(결정 day5-17, 결정 15를 고침).

한쪽 채점자가 모든 문항에 한 라벨만 주면 p_e = p_o라 κ는 늘 0이다.
그때 일치율은 다른 쪽이 그 라벨을 준 비율일 뿐이라, 늘 같은 라벨만
내는 채점기도 높게 나온다. 그래서 통과도 미달도 아닌 '판단 보류'.
퇴화가 아니면 κ ≥ KAPPA_MIN(0.6).
"""

import math

import pytest

from ragkit.eval.agreement import compare, only_label
from ragkit.labs import agreement
from ragkit.labs.agreement import KAPPA_MIN, basis, verdict

ALL = "모두 뒷받침"


def test_only_label():
    assert only_label([ALL] * 3) == ALL
    assert only_label([ALL, "아님"]) is None


def test_one_sided_rater_makes_kappa_zero():
    """GPT 16건 모두 '모두 뒷받침', Gemini는 1건만 '아님'(실측 모양)."""
    gpt, gemini = [ALL] * 16, [ALL] * 15 + ["아님"]
    found = compare(gpt, gemini)
    assert found.only == (ALL, None)
    assert found.degenerate()
    assert found.kappa.mean == pytest.approx(0.0)
    assert found.rate.mean == pytest.approx(15 / 16)


def test_degenerate_is_on_hold():
    found = compare([ALL] * 16, [ALL] * 15 + ["아님"])
    assert verdict(found) == "판단 보류(근거 없는 답이 표본에 없음)"
    assert basis(found) == (
        "GPT가 16건 모두 '모두 뒷받침' → 한쪽이 한 라벨뿐이라 κ는 늘 "
        "0(p_e = p_o). 이때 일치율 0.94는 Gemini가 '모두 뒷받침'을 준 "
        "비율과 같아 판단 근거가 못 됨")


def test_always_same_label_judge_is_not_passed():
    """늘 '모두 뒷받침'만 내는 채점기는 일치율 1.00이어도 보류."""
    found = compare([ALL] * 15 + ["아님"], [ALL] * 16)
    assert found.rate.mean == pytest.approx(15 / 16)
    assert verdict(found) == "판단 보류(근거 없는 답이 표본에 없음)"
    assert basis(found).startswith("Gemini가 16건 모두 '모두 뒷받침'")
    assert "GPT가 '모두 뒷받침'을 준 비율" in basis(found)


def test_degenerate_on_hold_whatever_the_rate():
    """일치율이 높든 낮든 퇴화면 보류(일치율 문턱은 쓰지 않는다)."""
    for wrong in (1, 2, 5):
        found = compare(["맞음"] * 10, ["맞음"] * (10 - wrong)
                        + ["틀림"] * wrong)
        assert verdict(found) == "판단 보류(틀린 답이 표본에 없음)"
    assert not hasattr(agreement, "AGREE_MIN")


def test_both_one_label_is_degenerate_too():
    found = compare(["맞음"] * 5, ["맞음"] * 5)
    assert found.only == ("맞음", "맞음") and found.degenerate()
    assert math.isnan(found.kappa.mean)
    assert verdict(found) == "판단 보류(틀린 답이 표본에 없음)"
    assert basis(found) == (
        "GPT가 5건 모두 '맞음', Gemini가 5건 모두 '맞음' → 두 쪽 모두 "
        "한 라벨뿐이라 κ 계산 불가. 일치율 1.00도 판단 근거가 못 됨")


def test_not_degenerate_uses_kappa_not_rate():
    """두 쪽 모두 라벨이 섞이면 일치율이 높아도 κ로만 본다."""
    a = ["맞음"] * 9 + ["틀림"]
    b = ["맞음"] * 8 + ["틀림", "맞음"]  # 일치율 0.8, κ < 0
    found = compare(a, b)
    assert not found.degenerate()
    assert verdict(found) == "사람 확인 필요"
    assert basis(found).startswith("κ -0.11 < 0.6")
    high = compare(["맞음"] * 19 + ["틀림"],
                   ["맞음"] * 18 + ["틀림", "맞음"])  # 일치율 0.9
    assert high.rate.mean >= 0.9 and high.kappa.mean < KAPPA_MIN
    assert verdict(high) == "사람 확인 필요"


def test_kappa_boundary():
    """κ 문턱 0.6 바로 위·아래(퇴화 아님)."""
    # 10건, 맞음 5·틀림 5 대 맞음 5·틀림 5, 불일치 2건: κ = 0.6
    a = ["맞음"] * 5 + ["틀림"] * 5
    b = ["맞음"] * 4 + ["틀림", "맞음"] + ["틀림"] * 4
    at = compare(a, b)
    assert at.kappa.mean == pytest.approx(KAPPA_MIN)
    assert verdict(at) == "자동 채점"
    b2 = ["맞음"] * 3 + ["틀림"] * 2 + ["맞음"] * 2 + ["틀림"] * 3
    below = compare(a, b2)  # 불일치 4건: κ = 0.2
    assert verdict(below) == "사람 확인 필요"


def test_no_pairs():
    assert verdict(None) == "사람 확인 필요"
    assert basis(None) == "견줄 문항 없음"
