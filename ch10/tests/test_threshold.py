"""5장 임계값 고르기: 오거절 10% 이하 중 답 없음 거절이 가장 많은 값."""

from ragkit.labs.threshold import pick_threshold


def test_pick_highest_refusal_under_cap():
    rows = [(0.60, 0, 0), (0.65, 3, 2), (0.69, 8, 5), (0.70, 9, 6)]
    assert pick_threshold(rows) == (0.69, 8, 5)  # 6/50은 10%를 넘음


def test_ties_take_lower_threshold():
    rows = [(0.60, 2, 1), (0.65, 2, 3), (0.70, 1, 9)]
    assert pick_threshold(rows) == (0.60, 2, 1)
