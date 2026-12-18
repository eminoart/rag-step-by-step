"""부트스트랩 신뢰 구간(4장): 문항을 다시 뽑아 점수가 얼마나 흔들리나.

60문항에서 n개를 '중복을 허락해' 다시 뽑아 평균을 낸다. 이것을
1,000번 하면 평균 1,000개가 생기고, 그 가운데 95%가 들어가는
범위(2.5%~97.5% 백분위)를 구간으로 쓴다.
"""

from dataclasses import dataclass

import numpy as np

N_RESAMPLES = 1000
SEED = 0
LEVEL = 0.95


@dataclass(frozen=True)
class Interval:
    mean: float  # 원래 문항으로 낸 평균
    low: float
    high: float

    def excludes_zero(self) -> bool:
        """차이 구간이 0을 넘지 않으면(한쪽에 있으면) 차이가 보인다."""
        return self.low > 0 or self.high < 0


def bootstrap_ci(
    scores, n_resamples: int = N_RESAMPLES, seed: int = SEED,
    level: float = LEVEL,
) -> Interval:
    """문항별 점수의 평균과 백분위 구간."""
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    # (재표본 수, 문항 수) 크기로 문항 번호를 한 번에 뽑는다
    rows = rng.integers(0, len(scores), size=(n_resamples, len(scores)))
    means = scores[rows].mean(axis=1)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(scores.mean()), float(low), float(high))


def paired_diff_ci(base, new, **options) -> Interval:
    """같은 문항으로 잰 두 실행의 차이(new − base) 구간.

    문항마다 차이를 먼저 빼고 재표본한다. 두 실행을 같은 문항 번호로
    함께 뽑는 것과 같다(짝지은 부트스트랩).
    """
    diff = np.asarray(new, dtype=float) - np.asarray(base, dtype=float)
    return bootstrap_ci(diff, **options)
