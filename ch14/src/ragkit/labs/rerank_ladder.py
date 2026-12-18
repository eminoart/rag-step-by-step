"""9장 표: 후보 수(10·20·50) × 리랭커(A·B)의 점수와 지연.

uv sync --locked --group open
uv run python -m ragkit.labs.rerank_ladder          # 캐시 재생
uv run python -m ragkit.labs.rerank_ladder --live   # A를 내 CPU로 다시 잼

기준은 2부 기본 검색인 뜻 검색(7장 ⑤, 리랭커 없음)이다. 후보는 8장
하이브리드 RRF 상위 n개, 다시 고른 뒤 상위 10으로 점수를 매긴다.
리랭커 A는 로컬 CPU 기본 경로, B는 비교 칸이다(이 장비 CPU 시간,
코랩 GPU 시간은 labs.rerank_colab). 마지막에 결과 전에 정한 규칙
(결정 6)으로 리랭커를 붙일지 정하고, 정답성은 보고만 한다.
"""

import argparse

from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import answer_rate, costs, mean_ci, metric_values
from ragkit.labs.fintech import print_cost
from ragkit.labs.keyword import paired_ci, prepare
from ragkit.labs.rerank_runs import (
    BUDGET, POOLS, Cell, answer_and_grade, candidate_seconds, candidates,
    choose_reranker, ci_text, passes, pool_cell, rerank_cell,
)
from ragkit.rerank import LARGE, SMALL, Reranker

METRICS = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "ndcg@10": "nDCG@10",
           "recall@5": "Recall@5"}


def main() -> None:
    args = parse_args()
    log = costs()
    setup = prepare(log)
    base = Cell(setup.dense, [0.0] * len(setup.items), "-")
    pool = candidates(setup)
    small = Reranker(SMALL, live=args.live)
    large = Reranker(LARGE)
    with friendly_errors():
        a = [rerank_cell(setup, pool, small, n, f"A 후보 {n}")
             for n in POOLS]
        b = [rerank_cell(setup, pool, large, n, f"B 후보 {n}")
             for n in POOLS]
    plain = [pool_cell(setup, pool, n) for n in POOLS]
    print(f"[9장 다시 고르기] 답 있음 {len(metric_values(base.run, 'hit@1'))}"
          f"문항, 청크 {len(setup.dense.chunks)}개, 후보 = 하이브리드 RRF")
    scores(base, [base, plain[0]] + a + b)
    speed(a + b, small)
    extra(setup)
    decide(base, a, b)
    correctness(base, a, log)
    print_cost(log)


def parse_args():
    p = argparse.ArgumentParser(description="9장 리랭커 표")
    p.add_argument("--live", action="store_true",
                   help="리랭커 A를 이 장비에서 다시 잰다(저장 안 함)")
    return p.parse_args()


def scores(base: Cell, cells: list[Cell]) -> None:
    print("| 칸 | " + " | ".join(METRICS.values())
          + " | Hit@1 차이 | MRR@10 차이 |")
    print("|---|---|---|---|---|---|---|")
    for cell in cells:
        values = [mean_ci(list(metric_values(cell.run, m).values()))
                  for m in METRICS]
        diffs = ["-" if cell is base else
                 ci_text(paired_ci(base.run, cell.run, m))
                 for m in ("hit@1", "mrr@10")]
        print(f"| {cell.name} | " + " | ".join(values + diffs) + " |")
    print("  점수 [95% 구간], 차이는 뜻 검색 대비 짝 차이(1,000번·시드 0)")


def speed(cells: list[Cell], small: Reranker) -> None:
    print("[지연] 질문당 다시 고르기 시간(76문항, 초)")
    print("| 칸 | p50 | p95 | 장비 |")
    print("|---|---|---|---|")
    for c in cells:
        print(f"| {c.name} | {c.p50:.2f} | {c.p95:.2f} | {c.device} |")
    if small.load_seconds is not None:  # 이번 실행에 모델을 불렀으면
        print(f"  리랭커 A 불러오기 {small.load_seconds}초(첫 실행은 "
              "내려받기 포함, 지연에 넣지 않음)")


def extra(setup) -> None:
    """BM25 + RRF가 더하는 시간(이 장비에서 매번 잼)."""
    sec = sorted(candidate_seconds(setup))
    p95 = sec[int(0.95 * (len(sec) - 1))] * 1000
    print(f"  후보 만들기(BM25 + RRF)는 질문당 p95 약 {p95:.0f}ms"
          "(실행마다 조금 다름, 판정에는 리랭커 시간만 씀)")


def decide(base: Cell, a: list[Cell], b: list[Cell]) -> None:
    print(f"[결정 6] 결과 전에 정한 규칙: Hit@1·MRR@10 짝 차이 구간이 둘 다 "
          f"0보다 크고 질문당 추가 지연 p95 ≤ {BUDGET:.0f}초")
    for cell in a + b:
        ok, cis = passes(base.run, cell)
        print(f"  {cell.name}: " + ", ".join(
            f"{METRICS[m]} {ci_text(ci)}" for m, ci in cis.items())
              + f", p95 {cell.p95:.2f}초 → {'통과' if ok else '못 넘음'}")
    chosen = choose_reranker(base.run, a)  # 기본 경로(로컬 CPU)는 A
    if chosen is None:
        print("  → 리랭커 A의 어느 칸도 넘지 못함: 2부 기본은 뜻 검색 그대로"
              "(리랭커 없음)")
    else:
        print(f"  → 2부 기본: 뜻 검색 + RRF 후보 + {chosen.name}")


def correctness(base: Cell, a: list[Cell], log) -> None:
    """리랭커 없음과 최종 칸만 답하고 채점한다(정답성만)."""
    final = choose_reranker(base.run, a) or a[1]  # 없으면 A 후보 20
    for cell in (base, final):
        answer_and_grade(cell.run, log)
    print(f"[정답성] 리랭커 없음과 {final.name}만(judge-v2, 보고만)")
    for cell in (base, final):
        print(f"  {cell.name}: {answer_rate(cell.run.grades, 'correct')}")
    print("  짝 차이: " + ci_text(paired_ci(base.run, final.run,
                                          "correct")))


if __name__ == "__main__":
    main()
