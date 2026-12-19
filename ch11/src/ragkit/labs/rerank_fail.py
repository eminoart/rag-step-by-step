"""리랭커가 1위를 바꾼 문항: 고친 것과 망친 것(9장 실패 사례).

uv run python -m ragkit.labs.rerank_fail

벡터 검색(리랭커 없음)과 리랭커 A 최종 칸(labs.rerank_ladder와 같은 칸)의
1위가 정답 근거인지(Hit@1)를 문항마다 견준다. 맞음·틀림이 바뀐 문항만
찍고, 바뀐 1위가 정답 문서의 형제 상품(이름 앞 단어가 같은 다른 상품)이면
따로 표시한다. 두 칸의 답 판정(정답성, labs.rerank_ladder 캐시)도 붙인다.
"""

from ragkit.labs.common import friendly_errors
from ragkit.labs.cross_encoder import first_line
from ragkit.labs.fintech import costs, metric_values, print_cost
from ragkit.labs.keyword import prepare, product_in
from ragkit.labs.name_confusion import siblings
from ragkit.labs.rerank_runs import (
    POOLS, Cell, answer_and_grade, candidates, choose_reranker,
    rerank_cell,
)
from ragkit.rerank import SMALL, Reranker


def main() -> None:
    log = costs()
    setup = prepare(log)
    base = setup.dense
    pool = candidates(setup)
    small = Reranker(SMALL)
    with friendly_errors():
        a = [rerank_cell(setup, pool, small, n, f"A 후보 {n}")
             for n in POOLS]
    final: Cell = choose_reranker(base, a) or a[1]
    for run in (base, final.run):
        answer_and_grade(run, log)
    verdicts = [{g.id: g.verdict or "거절" for g in run.grades}
                for run in (base, final.run)]
    before = metric_values(base, "hit@1")
    after = metric_values(final.run, "hit@1")
    titles = base.titles()
    print(f"[1위 맞음·틀림이 바뀐 문항] 벡터 검색 → {final.name}(답 있음 문항만)")
    counts = {"고침": 0, "망침": 0, "그대로": 0}
    for item in setup.items:
        if item.id not in before:
            continue
        old = base.ranked[item.id][0].chunk
        new = final.run.ranked[item.id][0].chunk
        kind = change(before[item.id], after[item.id])
        counts[kind] += 1
        if kind == "그대로":
            continue
        gold = sorted({e.doc_id for e in item.evidence})
        note = sibling_note(new.doc_id, gold, titles)
        print(f"[{kind}{note}] {item.id} {item.question}")
        same = old.doc_id == new.doc_id
        print(f"  정답 {', '.join(gold)} / 벡터 1위 {label(old, titles, same)}"
              f" → A 1위 {label(new, titles, same)}")
        print(f"  답 판정: 벡터 {verdicts[0][item.id]} → "
              f"A {verdicts[1][item.id]}")
    print(f"  고침 {counts['고침']}, 망침 {counts['망침']}, "
          f"1위 맞음·틀림이 그대로 {counts['그대로']}")
    print_cost(log)


def label(chunk, titles: dict, same_doc: bool) -> str:
    """문서 번호·제목. 같은 문서 안에서 바뀌었으면 청크 첫 줄도."""
    text = f"{chunk.doc_id} {titles[chunk.doc_id]}"
    return f"{text} '{first_line(chunk.text)}'" if same_doc else text


def change(before: float, after: float) -> str:
    if after > before:
        return "고침"
    if after < before:
        return "망침"
    return "그대로"


def sibling_note(top: str, gold: list[str], titles: dict) -> str:
    """새 1위가 정답 문서와 형제 상품이면 표시한다."""
    mine = product_in(titles[top])
    for doc in gold:
        other = product_in(titles[doc])
        if mine and other and siblings(mine, other):
            return " · 형제 상품"
    return ""


if __name__ == "__main__":
    main()
