"""청크에 문맥 붙이기 한 번 보기(10장): 9장이 넘긴 f099로.

uv run python -m ragkit.labs.add_context

f099는 정기예금 6개월 기본금리를 묻는다. 9장 리랭커 A는 상품설명서
대신 '정기예금 기본금리 변경 안내' 공지를 1위로 올렸다. 두 문서의
청크에 붙은 문맥 문장을 보이고, 문맥을 붙이기 전후 벡터 검색 순위를
견준다. 마지막에 청크 124개 전부의 색인 비용을 찍는다.
"""

from ragkit.contextualize import with_context
from ragkit.labs.fintech import costs, print_cost
from ragkit.labs.keyword import prepare
from ragkit.labs.transform_runs import (
    PRICE_DAY, build_context, ranked_by, tally,
)

QUESTION = "f099"
DOCS = ("pds-02", "ntc-01")  # 정답 문서(상품설명서)와 9장에서 밀어낸 공지


def main() -> None:
    log = costs()
    setup = prepare(log)
    index = build_context(setup, log)
    item = next(i for i in setup.items if i.id == QUESTION)
    n = setup.items.index(item)
    query = setup.queries[n][None, :]
    before = order(ranked_by(setup.dense.vectors, query))
    after = order(ranked_by(index.vectors, query))
    print(f"[질문] {item.id} {item.question}")
    print(f"  정답 근거: {', '.join(e.doc_id for e in item.evidence)}")
    chunks = setup.dense.chunks
    for k, chunk in enumerate(chunks):
        if chunk.doc_id not in DOCS or k not in after[:10]:
            continue
        head = chunk.text.splitlines()[0]
        print(f"\n[{chunk.doc_id} '{head}'] 벡터 검색 {rank(before, k)}"
              f" → 문맥 붙인 뒤 {rank(after, k)}")
        shown = with_context(index.added[k], chunk.text)
        lines = [ln for ln in shown.splitlines() if ln.strip()]
        for line in lines[:3]:
            print(f"  {line}")
        print("  …")
    summary(index)
    print_cost(log)


def order(ranked) -> list[int]:
    return [k for k, _ in ranked]


def rank(order_: list[int], k: int) -> str:
    return f"{order_.index(k) + 1}위" if k in order_ else "50위 밖"


def summary(index) -> None:
    gen, embed = tally(index.gen), tally(index.embed)
    gen_later = tally(index.gen, PRICE_DAY)
    lengths = [len(a) for a in index.added]
    print(f"\n[색인 비용] 문맥 만들기 {gen['calls']}회(청크마다 문서 전체를"
          f" 넣음): 입력 {gen['input']:,} · 출력 {gen['output']:,}토큰, "
          f"${gen['usd']:.4f}")
    print(f"  문맥 붙인 청크 다시 임베딩: 입력 {embed['input']:,}토큰, "
          f"${embed['usd']:.4f}")
    print(f"  합계 ${gen['usd'] + embed['usd']:.4f}(색인 때 한 번, "
          f"{PRICE_DAY} 단가도 ${gen_later['usd'] + embed['usd']:.4f})")
    print(f"  붙인 문맥 평균 {sum(lengths) / len(lengths):.0f}자, "
          "질문할 때 더 드는 호출 0회")


if __name__ == "__main__":
    main()
