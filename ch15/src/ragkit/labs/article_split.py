"""조항 번호 11문항을 가른다: 검색이 놓친 것 / 찾고도 틀린 것(결정 2).

uv run python -m ragkit.labs.article_split

7장 ⑤(벡터 검색)에서 조항 번호 문항마다 정답 근거가 몇 위였는지와
답이 맞았는지를 함께 본다.
  놓침        상위 5(답에 넣는 청크)에 정답 근거가 없다 → 검색 문제
  찾고도 틀림  상위 5에 있는데 답이 틀렸다 → 읽고 따라가기 문제
같은 문항을 BM25(품사 고르기)와 하이브리드 RRF로 다시 찾고 답한다.
"""

from ragkit.labs.fintech import K, costs, print_cost, search_scores
from ragkit.labs.keyword import (
    FUSE_WITH, answer_and_grade, as_run, bm25_ranked, dense_ranked,
    prepare, rrf_ranked, tag_ids,
)

REASON = 60  # 틀린 이유는 앞 60자만


def main() -> None:
    log = costs()
    setup = prepare(log)
    ids = tag_ids(setup.items, "조항 번호")
    keyword = bm25_ranked(setup, FUSE_WITH)
    runs = [setup.dense, as_run(setup, "BM25 품사 고르기", keyword),
            as_run(setup, "하이브리드 RRF",
                   rrf_ranked(dense_ranked(setup), keyword))]
    for run in runs:
        answer_and_grade(run, log, only=ids)
    print(f"[조항 번호] {len(ids)}문항, 정답 근거의 순위와 답(상위 {K}개를 "
          "답에 넣음)")
    names = " | ".join(r.recipe.name for r in runs)
    print(f"| 문항 | {names} |")
    print("|---|" + "---|" * len(runs))
    for item in [i for i in setup.items if i.id in ids]:
        cells = [cell(run, item) for run in runs]
        print(f"| {item.id} | " + " | ".join(cells) + " |")
    print("  칸: 정답 근거 순위(10위 밖은 -) · 판정 · 가르기")
    for run in runs:
        print(f"[{run.recipe.name}] " + summary(run, ids))
    wrong(runs[0], ids)
    print_cost(log)


def first_rank(run, item) -> int | None:
    mrr = search_scores(run, [item])[0]["scores"]["mrr@10"]
    return round(1 / mrr) if mrr else None


def split(run, item) -> str:
    rank = first_rank(run, item)
    if rank is None or rank > K:
        return "놓침"
    grade = next(g for g in run.grades if g.id == item.id)
    return "맞음" if grade.verdict == "맞음" else "찾고도 틀림"


def cell(run, item) -> str:
    rank = first_rank(run, item)
    grade = next(g for g in run.grades if g.id == item.id)
    verdict = "거절" if grade.refused else grade.verdict
    return f"{rank or '-'} · {verdict} · {split(run, item)}"


def summary(run, ids: set[str]) -> str:
    items = [i for i in run.items if i.id in ids]
    kinds = [split(run, i) for i in items]
    return ", ".join(f"{k} {kinds.count(k)}"
                     for k in ("맞음", "놓침", "찾고도 틀림"))


def wrong(run, ids: set[str]) -> None:
    """벡터 검색에서 틀린 문항의 질문과 채점 이유."""
    for item in [i for i in run.items if i.id in ids]:
        grade = next(g for g in run.grades if g.id == item.id)
        if grade.verdict == "맞음":
            continue
        print(f"[틀림] {item.id} {item.question}")
        print(f"  채점 이유: {grade.reason[:REASON]}")


if __name__ == "__main__":
    main()
