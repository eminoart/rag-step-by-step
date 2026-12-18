"""누수 검사가 잡는 것(부록 ① 5단계, 실패 장면).

uv run python -m ragkit.labs.train_embed --leak   # 먼저(학습)
uv run python -m ragkit.labs.leak_check

평가 질문 67개를 학습 쌍에 '일부러' 섞어 학습한 칸이 점수를 얼마나
부풀리는지 보고, 같은 누수 검사가 섞은 쌍을 잡는지 확인한다.
이 칸은 보여 주기 위한 것이다. 실제로는 걸린 쌍을 빼고 학습한다.
"""

import sys

import numpy as np

from ragkit.embed import E5_SMALL
from ragkit.finetune.leak import find_leaks
from ragkit.labs.fintech import costs, mean_ci, metric_values, print_cost
from ragkit.labs.finetune_report import diffs
from ragkit.labs.keyword import prepare
from ragkit.labs.model_runs import (
    E5_LEAKED, E5_TUNED, EvalPair, open_run, pair_set, read_trained,
)

NEED = """\
평가 질문을 섞은 칸의 학습 기록이 없습니다.
  uv run python -m ragkit.labs.train_embed --leak
을 먼저 실행하세요."""


def main() -> None:
    log = costs()
    setup = prepare(log)
    trained = read_trained()
    if "e5-small-leak" not in trained or "e5-small-ft" not in trained:
        sys.exit(NEED)
    ps = pair_set(setup, log)
    mixed = [(i, q) for i, q in zip(setup.items, setup.queries)
             if i.answerable]
    t = trained["e5-small-leak"]
    print(f"[일부러 섞은 칸] 누수 검사 통과 쌍 {len(ps.kept)}개 + 평가 "
          f"질문 {len(mixed)}개 = {t['examples']}줄로 학습")
    origin, _ = open_run(setup, E5_SMALL, "원 e5-small")
    clean, _ = open_run(setup, E5_TUNED, "미세조정(누수 검사 통과 쌍)")
    leaked, _ = open_run(setup, E5_LEAKED, "미세조정(평가 질문 섞음)")
    print("| 칸 | Hit@1 | MRR@10 | 원 대비 Hit@1 | 원 대비 MRR@10 |")
    print("|---|---|---|---|---|")
    for run in (origin, clean, leaked):
        cells = [mean_ci(list(metric_values(run, m).values()))
                 for m in ("hit@1", "mrr@10")]
        gap = ["-", "-"] if run is origin else diffs(origin, run)
        print(f"| {run.recipe.name} | " + " | ".join(cells + gap) + " |")
    puffed = diffs(clean, leaked)
    print(f"  섞은 칸 − 통과 쌍 칸(부푼 폭): Hit@1 {puffed[0]}, "
          f"MRR@10 {puffed[1]}")
    caught(ps, setup, mixed)
    print_cost(log)


def caught(ps, setup, mixed) -> None:
    """섞은 쌍 전체에 같은 누수 검사를 다시 돌린다."""
    pairs = [p for p in ps.pairs if p.id in {k.id for k in ps.kept}]
    vectors = [v for p, v in zip(ps.pairs, ps.vectors)
               if p.id in {k.id for k in ps.kept}]
    pairs += [EvalPair(f"섞음-{i.id}", i.question) for i, _ in mixed]
    vectors += [q for _, q in mixed]
    leaks = find_leaks(pairs, np.array(vectors), setup.items,
                       setup.queries)
    from_eval = sum(1 for leak in leaks if leak.pair_id.startswith("섞음"))
    print(f"[누수 검사] 섞은 학습 쌍 {len(pairs)}개를 같은 기준으로 보면 "
          f"걸린 쌍 {len(leaks)}개")
    print(f"  섞은 평가 질문 {len(mixed)}개 중 {from_eval}개, 원래 쌍 "
          f"{len(leaks) - from_eval}개(이미 한 번 걸러 냄)")
    print("  → 걸린 쌍을 빼면 누수 검사 통과 쌍과 같아진다")


if __name__ == "__main__":
    main()
