"""점수 차이를 믿어도 되나: 부트스트랩을 작은 예부터(4장).

uv run python -m ragkit.labs.bootstrap_demo

① 문항 5개짜리 점수로 '다시 뽑기'를 세 번 손으로 보인다.
② v0의 Hit@1(50문항)을 1,000번 다시 뽑아 평균이 퍼진 모양과
   95% 구간(2.5%·97.5% 백분위)을 본다.
③ 같은 v0를 2장 문항(9개)만으로 재면 구간이 얼마나 넓은지 본다.
"""

import argparse

import numpy as np

from ragkit.eval.bootstrap import N_RESAMPLES, SEED, bootstrap_ci
from ragkit.labs.common import print_cost
from ragkit.labs.evaluate import evalset_option, run_v0, v0_llm

METRIC = "hit@1"  # 대표 지표. Recall@5는 거의 1이라 퍼짐이 잘 안 보인다


def small_example() -> None:
    scores = np.array([1, 0, 1, 1, 0])
    rng = np.random.default_rng(SEED)
    print(f"[① 작은 예] 문항 5개 점수 {scores.tolist()}, "
          f"평균 {scores.mean():.2f}")
    for n in range(1, 4):
        rows = rng.integers(0, len(scores), size=len(scores))
        picked = scores[rows]
        print(f"  다시 뽑기 {n}: 문항 번호 {rows.tolist()} → 점수 "
              f"{picked.tolist()} → 평균 {picked.mean():.2f}")


def spread(scores: list[float]) -> None:
    """1,000번 다시 뽑은 평균의 분포를 숫자와 막대로."""
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(SEED)
    rows = rng.integers(0, len(scores), size=(N_RESAMPLES, len(scores)))
    means = scores[rows].mean(axis=1)
    marks = np.percentile(means, [0, 2.5, 50, 97.5, 100])
    print(f"  평균 {N_RESAMPLES:,}개: 최소 {marks[0]:.2f}, 2.5% "
          f"{marks[1]:.2f}, 가운데 {marks[2]:.2f}, 97.5% {marks[3]:.2f}, "
          f"최대 {marks[4]:.2f}")
    low, high = np.floor(marks[0] * 20), np.ceil(marks[4] * 20)
    edges = np.arange(low, high + 1) / 20  # 0.05 간격
    counts, _ = np.histogram(means, bins=edges)
    for left, count in zip(edges, counts):
        bar = "#" * round(count / 10)
        print(f"  {left:.2f}~{left + 0.05:.2f} {count:>4} {bar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="부트스트랩 작은 예부터")
    evalset_option(parser)
    args = parser.parse_args()
    small_example()
    llm = v0_llm()
    run = run_v0(llm, args.evalset)
    every = [r["scores"][METRIC] for r in run["rows"]]
    seeds = [r["scores"][METRIC] for r in run["rows"]
             if r["source"] == "seed"]
    print(f"[② v0 Hit@1] {run['evalset']['name']} {len(every)}문항")
    spread(every)
    for label, scores in (("2장 문항만", seeds), ("전체", every)):
        ci = bootstrap_ci(scores)
        print(f"[③ {label} {len(scores)}문항] {ci.mean:.2f} "
              f"[{ci.low:.2f}, {ci.high:.2f}], 폭 {ci.high - ci.low:.2f}")
    print_cost(llm)


if __name__ == "__main__":
    main()
