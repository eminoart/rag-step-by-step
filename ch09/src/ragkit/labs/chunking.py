"""청킹 네 방식 × 크기 세 가지를 같은 평가 세트로 잰다(7장).

uv run python -m ragkit.labs.chunking

읽기는 모두 ③(pdfplumber 표·HTML 칸 나누기·행 문장·잡음 지우기)로
같고 청크만 다르다. 크기는 300/60, 500/100, 800/150(겹침은 고정
길이·문장만 쓴다). 기준은 ③ 그대로인 fixed-500/100이다.
"""

from ragkit.chunk import METHODS
from ragkit.labs.fintech import (
    PARSED, answer_rate, answer_run, chunk_stats, costs, grade_run,
    judge, mean_ci, metric_values, open_fintech, paired, print_cost,
    search_run, tagged, with_chunks,
)

SIZES = ((300, 60), (500, 100), (800, 150))
BASE = "fixed-500/100"


def recipes():
    for method in METHODS:
        for size, overlap in SIZES:
            yield with_chunks(PARSED, method, size, overlap)


def main() -> None:
    items, meta = open_fintech()
    log = costs()
    jg = judge(log)
    table = tagged(items, "표 근거")
    article = tagged(items, "조항 번호")
    print(f"[평가 세트] {meta['name']}({meta['status']}), 표 근거 "
          f"{len(table)}·조항 번호 {len(article)}문항")
    runs = {}
    for recipe in recipes():
        run = search_run(recipe, items, log)
        answer_run(run)
        grade_run(jg, run)
        runs[recipe.name] = run
    print("| 칸 | 청크 | Recall@5 | MRR@10 | Recall@5(표) | "
          "Recall@5(조항) | 정답성 | 충실도 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, run in runs.items():
        print(f"| {name} | {chunk_stats(run)} | {score(run, 'recall@5')} "
              f"| {score(run, 'mrr@10')} | "
              f"{score(run, 'recall@5', table)} | "
              f"{score(run, 'recall@5', article)} | "
              f"{answer_rate(run.grades, 'correct')} | "
              f"{answer_rate(run.grades, 'faithful')} |")
    base = runs[BASE]
    print(f"[{BASE} 대비 짝 차이] Recall@5 · 정답성")
    for name, run in runs.items():
        if name != BASE:
            print(f"  {name}: {paired(base, run, 'recall@5')} · "
                  f"{paired(base, run, 'correct')}")
    print_cost(log)


def score(run, metric: str, ids: set[str] | None = None) -> str:
    return mean_ci(list(metric_values(run, metric, ids).values()))


if __name__ == "__main__":
    main()
