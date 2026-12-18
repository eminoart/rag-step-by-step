"""부트스트랩 구간(4장)."""

import numpy as np
import pytest

from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci


def test_same_seed_same_interval():
    scores = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    assert bootstrap_ci(scores) == bootstrap_ci(scores)


def test_interval_holds_mean():
    scores = [1] * 35 + [0] * 15  # 50문항 중 35개 맞음 = 0.70
    ci = bootstrap_ci(scores)
    assert ci.mean == pytest.approx(0.70)
    assert ci.low < 0.70 < ci.high
    # 이론값 ±1.96×√(0.7×0.3/50) ≈ ±0.13 근처
    assert 0.10 < (ci.high - ci.low) / 2 < 0.16


def test_constant_scores_zero_width():
    ci = bootstrap_ci([1.0] * 20)
    assert (ci.low, ci.high) == (1.0, 1.0)


def test_paired_is_bootstrap_of_difference():
    a = np.array([1, 0, 1, 1, 0, 1, 1, 0])
    b = np.array([1, 1, 1, 1, 0, 1, 1, 1])
    assert paired_diff_ci(a, b) == bootstrap_ci(b - a)
    assert paired_diff_ci(a, a).excludes_zero() is False


def test_paired_sees_small_consistent_gain():
    """문항마다 조금씩 좋아지면 따로 잰 구간은 겹쳐도 차이는 보인다."""
    rng = np.random.default_rng(1)
    base = rng.random(60)
    new = base + 0.03
    one, two = bootstrap_ci(base), bootstrap_ci(new)
    assert one.high > two.low  # 따로 보면 구간이 겹친다
    assert paired_diff_ci(base, new).excludes_zero()


def test_matches_scipy_percentile():
    """scipy(3장 open 그룹에 들어 있음)의 percentile 방식과 대조."""
    stats = pytest.importorskip("scipy.stats")
    scores = np.array([1] * 30 + [0] * 20, dtype=float)
    ours = bootstrap_ci(scores)
    theirs = stats.bootstrap(
        (scores,), np.mean, n_resamples=1000, method="percentile",
        random_state=0,
    ).confidence_interval
    assert ours.low == pytest.approx(theirs.low, abs=0.03)
    assert ours.high == pytest.approx(theirs.high, abs=0.03)
