"""일치도(6장): 두 채점자가 같은 문항에 같은 라벨을 줬나.

일치율 = 같은 라벨을 준 문항의 비율.
코언 카파 κ = (p_o − p_e) / (1 − p_e)
  p_o: 관측 일치율, p_e: 두 채점자가 각자의 라벨 비율대로 아무렇게나
  매겼을 때 우연히 일치할 확률. 한쪽 라벨이 몰려 있으면 일치율은
  높아도 카파는 낮다.
구간은 4장과 같은 부트스트랩(1,000번·시드 0)으로 낸다.
한쪽 채점자가 모든 문항에 한 라벨만 주면 p_e = p_o라 κ는 늘 0(둘 다
한 라벨이면 계산 불가)이다. 이것을 퇴화라 부르고 따로 표시한다.
"""

from dataclasses import dataclass

import numpy as np

from ragkit.eval.bootstrap import (
    LEVEL, N_RESAMPLES, SEED, Interval, bootstrap_ci,
)


def agreement_rate(a: list[str], b: list[str]) -> float:
    return float(np.mean(np.asarray(a) == np.asarray(b)))


def cohen_kappa(a: list[str], b: list[str]) -> float:
    """두 채점자가 모든 문항에 같은 한 라벨만 주면 정의되지 않는다(nan)."""
    a, b = np.asarray(a), np.asarray(b)
    labels = np.union1d(a, b)
    p_o = np.mean(a == b)
    # 라벨마다 (채점자 A의 비율 × 채점자 B의 비율)을 더한다
    p_e = sum(np.mean(a == k) * np.mean(b == k) for k in labels)
    if p_e == 1:
        return float("nan")
    return float((p_o - p_e) / (1 - p_e))


def kappa_ci(
    a: list[str], b: list[str], n_resamples: int = N_RESAMPLES,
    seed: int = SEED, level: float = LEVEL,
) -> Interval:
    """문항을 다시 뽑아 카파를 1,000번 낸다(4장 bootstrap_ci와 같은 법).

    다시 뽑은 문항이 모두 한 라벨이면 카파가 없어(nan) 그 회는 뺀다.
    """
    a, b = np.asarray(a), np.asarray(b)
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(a), size=(n_resamples, len(a)))
    kappas = np.array([cohen_kappa(a[r], b[r]) for r in rows])
    kappas = kappas[~np.isnan(kappas)]
    tail = (1 - level) / 2 * 100
    if len(kappas) == 0:
        return Interval(cohen_kappa(a, b), float("nan"), float("nan"))
    low, high = np.percentile(kappas, [tail, 100 - tail])
    return Interval(cohen_kappa(a, b), float(low), float(high))


def only_label(labels: list[str]) -> str | None:
    """모든 문항에 한 라벨만 줬으면 그 라벨, 아니면 None."""
    found = set(labels)
    return found.pop() if len(found) == 1 else None


@dataclass(frozen=True)
class Agreement:
    n: int
    rate: Interval  # 일치율과 구간
    kappa: Interval  # 카파와 구간
    only: tuple[str | None, str | None] = (None, None)  # 쪽마다 한 라벨

    def degenerate(self) -> bool:
        """한쪽이라도 한 라벨만 줬나(그러면 κ는 늘 0 또는 계산 불가)."""
        return any(label is not None for label in self.only)


def compare(a: list[str], b: list[str]) -> Agreement:
    """같은 문항 순서로 놓은 두 라벨 목록의 일치율·카파."""
    if len(a) != len(b) or not a:
        raise ValueError("두 라벨 목록의 길이가 같고 비어 있지 않아야 함")
    same = [float(x == y) for x, y in zip(a, b)]
    return Agreement(len(a), bootstrap_ci(same), kappa_ci(a, b),
                     (only_label(a), only_label(b)))


def confusion(
    a: list[str], b: list[str], labels: tuple[str, ...]
) -> list[list[int]]:
    """행 = 첫째 채점자 라벨, 열 = 둘째 채점자 라벨, 칸 = 문항 수."""
    return [[sum(x == r and y == c for x, y in zip(a, b))
             for c in labels] for r in labels]
