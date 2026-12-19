"""2부 최종 점수표(11장 3절): 7장 기준선 → 2부 최종.

uv run python -m ragkit.labs.part2_report

8~11장의 판정을 각 장의 규칙 그대로 다시 내고(결과는 바꾸지 않음),
넘은 칸만 2부 최종에 넣는다. 모두 캐시에서 재생한다(키·모델 없이).
2부 최종이 2부 기본과 같으면 정답성도 7장 채점을 그대로 쓴다.
"""

from dataclasses import replace

from ragkit.labs.fintech import (
    ANSWER_CACHE, BASELINE, JUDGE_CACHE, answer_llm, answer_run, costs,
    grade_run, judge, mean_ci, metric_values, paired, print_cost,
    search_run,
)
from ragkit.labs.finetune_report import device_of
from ragkit.labs.keyword import (
    FUSE_WITH, as_run, bm25_ranked, choose_default, dense_ranked, prepare,
    rrf_ranked,
)
from ragkit.labs.model_runs import (
    E5_TUNED, adopt, open_run, read_trained, tuned_a,
)
from ragkit.labs.rerank_runs import (
    POOLS, Cell, candidates, choose_reranker, rerank_cell,
)
from ragkit.labs.transform_runs import (
    KINDS, best_query, build_context, choose, context_cell, query_cell,
    transform_all,
)
from ragkit.rerank import SMALL, Reranker

METRICS = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "recall@5": "Recall@5",
           "correct": "정답성"}


def main() -> None:
    log = costs()
    setup = prepare(log)
    base = setup.dense
    print("[2부 판정] 각 장의 규칙(결과 전에 정함) 그대로 다시 낸 결과")
    pool = candidates(setup)
    lines = [ch08(setup), ch09(setup, pool), ch10(setup, log)]
    final, line = ch11(setup, pool)
    for chapter, text in lines + [line]:
        print(f"  {chapter}: {text}")
    start = search_run(BASELINE, setup.items, log)
    start = replace(start, recipe=replace(BASELINE,
                                          name="① 1부 최종(7장 기준선)"))
    for run in (start, base) + (() if final is base else (final,)):
        grade(run, log)
    scoreboard(start, base, final)
    print_cost(log)


def ch08(setup) -> tuple[str, str]:
    hybrid = as_run(setup, "하이브리드 RRF", rrf_ranked(
        dense_ranked(setup), bm25_ranked(setup, FUSE_WITH)))
    picked, _ = choose_default(setup.dense, hybrid)
    return "8장 하이브리드", ("넘음" if picked == "hybrid"
                            else "못 넘음 → 벡터 검색 유지")


def ch09(setup, pool) -> tuple[str, str]:
    base = Cell(setup.dense, [0.0] * len(setup.items), "-")
    ranker = Reranker(SMALL)
    cells = [rerank_cell(setup, pool, ranker, n, f"A 후보 {n}")
             for n in POOLS]
    chosen = choose_reranker(base.run, cells)
    return "9장 리랭커 A", ("못 넘음 → 리랭커 없음" if chosen is None
                          else f"넘음({chosen.name})")


def ch10(setup, log) -> tuple[str, str]:
    index = build_context(setup, log)
    done = {k: transform_all(setup, k, log) for k in KINDS}
    queries = [query_cell(setup, k, done[k]) for k in KINDS]
    top = best_query(queries)
    kind = next(k for k in KINDS if KINDS[k] == top.name)
    both = query_cell(setup, kind, done[kind], index)
    chosen = choose(setup.dense, queries + [context_cell(setup, index)],
                    both)
    return "10장 질의 변환·컨텍스트 검색", (
        "못 넘음 → 그대로" if chosen is None else f"넘음({chosen.name})")


def ch11(setup, pool):
    """채택된 칸이 있으면 그 칸이 2부 최종(둘 다면 리랭커 쪽은 표 밖)."""
    trained = read_trained()
    e5_ft, _ = open_run(setup, E5_TUNED, "미세조정 e5-small")
    a_ft = tuned_a(setup, pool, device_of(trained["reranker-a-ft"]))
    took = []
    if adopt(setup.dense, e5_ft):
        took.append(e5_ft)
    if adopt(setup.dense, a_ft.run, a_ft.p95):
        took.append(a_ft.run)
    if not took:
        return setup.dense, ("11장 미세조정", "e5-small·리랭커 A 모두 "
                             "못 넘음 → 2부 기본 그대로")
    names = ", ".join(r.recipe.name for r in took)
    return took[0], ("11장 미세조정", f"넘음({names})")


def grade(run, log) -> None:
    """정답성만(judge-v2). 7장 캐시에서 재생, 새 칸이면 API로 부르고
    cache/ch11-answers·ch11-judge에 쌓는다."""
    answers = ("ch08-answers", "ch09-answers", "ch10-answers")
    llm = answer_llm(log, "ch11-answers", (ANSWER_CACHE,) + answers)
    answer_run(run, None, llm)
    judged = ("ch08-judge", "ch09-judge", "ch10-judge", "ch06-judge")
    grade_run(judge(log, "ch11-judge", (JUDGE_CACHE,) + judged), run,
              faith=False)


def scoreboard(start, base, final) -> None:
    print("[2부 최종 점수표] fintech-v1 76문항(답 있음 67), 채점 judge-v2")
    names = [start.recipe.name, "⑤ 2부 기본(7장 ⑤, 8~10장 뒤 그대로)",
             "2부 최종(11장 판정 뒤)"]
    print("| 지표 | " + " | ".join(names) + " | 최종 − ① |")
    print("|---|---|---|---|---|")
    for m, label in METRICS.items():
        cells = [mean_ci(list(metric_values(r, m).values()))
                 for r in (start, base, final)]
        print(f"| {label} | " + " | ".join(cells)
              + f" | {paired(start, final, m)} |")
    same = "같음" if final is base else "다름"
    print(f"  2부 최종은 2부 기본과 {same}. 점수 [95% 구간], 차이는 같은 "
          "문항끼리 짝지은 부트스트랩(1,000번·시드 0)")


if __name__ == "__main__":
    main()
