"""이름을 정확히 물었는데 이름 비슷한 다른 것이 위에 오는가.

uv run python -m ragkit.labs.name_confusion

7장 ⑤(벡터 검색)에서 상품 이름이 든 질문 중, 1위 청크가 정답 문서가
아니고 다음 중 하나인 문항을 찾는다.
  형제 상품    이름 앞 단어가 같은 다른 상품('체크카드' 대 '체크카드 플러스')
  옛 값 FAQ   개정 공지보다 먼저 고친 FAQ(옛 값이 남아 있음)
찾은 문항마다 상위 3개와 벡터 검색의 답(판정), 키워드 검색·섞기에서
정답 근거 순위를 본다.
"""

from ragkit.eval.fintech_set import load_fin_facts
from ragkit.labs.fintech import FACTS_FILE, costs, print_cost
from ragkit.labs.keyword import (
    FUSE_WITH, USER_DICT, answer_and_grade, as_run, bm25_ranked,
    dense_ranked, prepare, product_in, rrf_ranked,
)
from ragkit.labs.article_split import first_rank

TOP = 3
LABELS = ("벡터", "BM25 품사", "BM25 + 사전", "RRF", "RRF + 사전")


def main() -> None:
    log = costs()
    setup = prepare(log)
    stale = stale_faqs()
    keyword = bm25_ranked(setup, FUSE_WITH)
    with_dict = bm25_ranked(setup, FUSE_WITH, USER_DICT)
    dense = dense_ranked(setup)
    runs = [setup.dense, as_run(setup, LABELS[1], keyword),
            as_run(setup, LABELS[2], with_dict),
            as_run(setup, LABELS[3], rrf_ranked(dense, keyword)),
            as_run(setup, LABELS[4], rrf_ranked(dense, with_dict))]
    titles = setup.dense.titles()
    kinds = {i.id: confusion(setup.dense, i, titles, stale)
             for i in setup.items}
    found = {i for i, kind in kinds.items() if kind}
    answer_and_grade(setup.dense, log, only=found)
    answers = {r.item.id: (r, g) for r, g in
               zip(setup.dense.rows, setup.dense.grades)}
    for item in [i for i in setup.items if i.id in found]:
        print(f"[{kinds[item.id]}] {item.id} {item.question}")
        print(f"  정답 문서 {', '.join(e.doc_id for e in item.evidence)}"
              f" ({product_in(item.question)})")
        for n, hit in enumerate(setup.dense.ranked[item.id][:TOP], 1):
            doc = hit.chunk.doc_id
            print(f"  벡터 {n}위 {hit.score:.3f} {doc} {titles[doc]}")
        ranks = " · ".join(f"{name} {first_rank(r, item) or '-'}"
                           for name, r in zip(LABELS, runs))
        row, grade = answers[item.id]
        print(f"  벡터 검색 답({grade.verdict or '거절'}): {row.text}")
        print(f"  정답 근거 순위: {ranks}")
    print(f"[찾은 문항] {len(found)}개(상품 이름이 든 답 있음 질문 중)")
    print_cost(log)


def stale_faqs() -> set[str]:
    _, _, data = load_fin_facts(FACTS_FILE)
    trap = next(t for t in data["trap"] if t["id"] == "trap-stale-faq")
    return set(trap["docs"])


def siblings(a: str, b: str) -> bool:
    """이름 앞 단어가 같은 다른 상품: 정기예금 / 정기예금 플러스."""
    return a != b and a.split()[0] == b.split()[0]


def confusion(run, item, titles: dict, stale: set[str]) -> str | None:
    """1위가 정답 문서가 아니고 형제 상품·옛 값 FAQ면 그 종류."""
    asked = product_in(item.question)
    if not item.answerable or asked is None:
        return None
    gold = {e.doc_id for e in item.evidence}
    top = run.ranked[item.id][0].chunk.doc_id
    if top in gold:
        return None
    other = product_in(titles[top])
    if other and siblings(asked, other):
        return "형제 상품"
    if top in stale:
        return "옛 값 FAQ"
    return None


if __name__ == "__main__":
    main()
