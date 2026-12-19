"""8장 사다리: 벡터 검색에 키워드 검색을 더하면 순위가 오르나.

uv run python -m ragkit.labs.keyword_ladder

벡터 검색(7장 ⑤) → BM25 공백 분리 → BM25 형태소 → BM25 품사 고르기
→ 하이브리드 RRF → 가중합 α 세 칸, 그리고 사용자 사전 한 칸.
주 지표는 Hit@1·MRR@10(결정 3), 차이는 벡터 검색과 짝지은 부트스트랩.
정답성은 세 칸(벡터·BM25 품사·RRF)만 답하고 채점한다(judge-v2).
마지막에 결과 전에 정한 규칙(결정 4)으로 2부 기본 검색을 고른다.
"""

from ragkit.labs.fintech import (
    answer_rate, costs, mean_ci, metric_values, print_cost,
)
from ragkit.labs.keyword import (
    FUSE_WITH, HOW_NAMES, RANK_METRICS, TAGS, answer_and_grade,
    choose_default, ladder, paired_ci, prepare, tag_ids, with_user_dict,
)

METRICS = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "recall@5": "Recall@5"}
JUDGED = ("벡터 검색(7장 ⑤)", HOW_NAMES[FUSE_WITH], "하이브리드 RRF")


def main() -> None:
    log = costs()
    setup = prepare(log)
    runs = ladder(setup)
    extra = with_user_dict(setup)
    counts = setup.meta["counts"]
    print(f"[8장 사다리] {setup.meta['name']}({setup.meta['status']}, "
          f"{counts['items']}문항 중 답 있음 {counts['answerable']}), "
          f"청크 {len(setup.dense.chunks)}개(7장 ⑤ 그대로)")
    table(runs[0], runs)
    print("[사용자 사전 한 칸] 상품 이름 14개를 한 단어로")
    table(runs[0], [runs[3], extra[0], runs[4], extra[1]])
    by_name = {r.recipe.name: r for r in runs}
    tags(setup, [by_name[n] for n in JUDGED])
    correctness(setup, [by_name[n] for n in JUDGED], log)
    decide(runs[0], runs[4], runs[5:])
    print_cost(log)


def table(base, runs) -> None:
    print("| 칸 | Hit@1 | MRR@10 | Recall@5 | Hit@1 차이 | MRR@10 차이 |")
    print("|---|---|---|---|---|---|")
    for run in runs:
        cells = [mean_ci(list(metric_values(run, m).values()))
                 for m in METRICS]
        diffs = ["-" if run is base else ci_text(paired_ci(base, run, m))
                 for m in RANK_METRICS]
        print(f"| {run.recipe.name} | " + " | ".join(cells + diffs)
              + " |")
    print("  점수 [95% 구간], 차이는 벡터 검색 대비 짝 차이(1,000번·시드 0)")


def ci_text(ci) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"


def tags(setup, runs) -> None:
    """태그별로 어디서 이기고 어디서 지나(Hit@1 · MRR@10)."""
    dense, hybrid = runs[0], runs[-1]
    names = " | ".join(r.recipe.name for r in runs)
    print("[태그별] Hit@1 · MRR@10")
    print(f"| 태그 | 문항 | {names} | RRF − 벡터(Hit@1) |")
    print("|---|---|" + "---|" * len(runs) + "---|")
    for tag in TAGS:
        ids = tag_ids(setup.items, tag)
        cells = [" · ".join(mean(r, m, ids) for m in RANK_METRICS)
                 for r in runs]
        diff = ci_text(paired_ci(dense, hybrid, "hit@1", ids))
        print(f"| {tag} | {len(ids)} | " + " | ".join(cells)
              + f" | {diff} |")
    print("  상품명 = 질문에 상품 이름(사용자 사전 14개)이 든 문항")


def mean(run, metric: str, ids: set[str]) -> str:
    values = list(metric_values(run, metric, ids).values())
    return f"{sum(values) / len(values):.2f}"


def correctness(setup, runs, log) -> None:
    """세 칸만 답하고 채점한다(정답성만, 충실도는 재지 않음)."""
    for run in runs:
        answer_and_grade(run, log)
    print("[정답성] 세 칸만(답 있음 67문항, judge-v2)")
    print("| 칸 | 정답성 | 조항 번호 | 표 근거 | 상품명 |")
    print("|---|---|---|---|---|")
    for run in runs:
        cells = [answer_rate(run.grades, "correct", tag_ids(
            setup.items, tag)) for tag in TAGS]
        print(f"| {run.recipe.name} | "
              f"{answer_rate(run.grades, 'correct')} | "
              + " | ".join(cells) + " |")
    print(f"  RRF − 벡터 짝 차이: "
          f"{ci_text(paired_ci(runs[0], runs[-1], 'correct'))}")


def decide(dense, hybrid, others) -> None:
    choice, cis = choose_default(dense, hybrid)
    print("[결정 4] 결과 전에 정한 규칙: RRF − 벡터의 Hit@1·MRR@10 짝 차이 "
          "구간이 둘 다 0보다 크면 하이브리드")
    print("  " + ", ".join(f"{METRICS[m]} {ci_text(ci)}"
                           for m, ci in cis.items()))
    if choice == "hybrid":
        print("  → 2부 기본 검색: 하이브리드 RRF")
    else:
        print("  → 2부 기본 검색: 벡터 검색 유지, 9장 리랭커 후보 풀은 "
              "하이브리드 RRF로 넓혀 다시 잰다")
    passed = [r.recipe.name for r in others
              if choose_default(dense, r)[0] == "hybrid"]
    print("  (참고) 가중합 칸 중 같은 규칙을 넘은 칸: "
          + (", ".join(passed) if passed else "없음"))


if __name__ == "__main__":
    main()
