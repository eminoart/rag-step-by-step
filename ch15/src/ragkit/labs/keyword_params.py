"""BM25 k1·b와 RRF k를 바꾸면 얼마나 흔들리나(민감도, 키 불필요).

uv run python -m ragkit.labs.keyword_params

값을 고르려는 것이 아니다. 평가 세트로 값을 고르면 그 세트에 맞춘
점수가 된다(4장). 사다리는 흔한 기본값(k1 1.2·b 0.75, RRF k 60)
그대로 두고, 여기서는 다른 값에서 결론이 뒤집히는지만 본다.
"""

from ragkit.labs.fintech import costs, metric_values, print_cost
from ragkit.labs.keyword import (
    FUSE_WITH, RANK_METRICS, as_run, bm25_ranked, dense_ranked, prepare,
    rrf_ranked,
)
from ragkit.search.bm25 import BM25, pos_tokens

BM25_VALUES = (  # (k1, b, 어디의 기본값)
    (1.2, 0.75, "Lucene·이 책"), (0.9, 0.4, "Anserini"),
    (1.5, 0.75, "rank-bm25"), (1.2, 0.0, "길이 맞춤 끔"),
    (1.2, 1.0, "길이 맞춤 최대"), (2.0, 0.75, "포화 느리게"),
)
RRF_KS = (1, 10, 60, 100)


def main() -> None:
    log = costs()
    setup = prepare(log)
    print("[BM25 품사 고르기] k1·b를 바꾸면")
    print("| k1 | b | 출처·뜻 | Hit@1 | MRR@10 |")
    print("|---|---|---|---|---|")
    for k1, b, note in BM25_VALUES:
        run = as_run(setup, note, bm25_ranked(setup, FUSE_WITH, k1=k1, b=b))
        print(f"| {k1} | {b} | {note} | {means(run)} |")
    run = as_run(setup, "번호 지키기 없이", no_protect(setup))
    print(f"| 1.2 | 0.75 | 조항 번호 지키기 없이 | {means(run)} |")
    dense, keyword = dense_ranked(setup), bm25_ranked(setup, FUSE_WITH)
    print("[RRF] k를 바꾸면(벡터 상위 50 + BM25 상위 50)")
    print("| k | Hit@1 | MRR@10 |")
    print("|---|---|---|")
    for k in RRF_KS:
        run = as_run(setup, f"k={k}", rrf_ranked(dense, keyword, k))
        print(f"| {k} | {means(run)} |")
    print(f"  벡터 검색(7장 ⑤): {means(setup.dense)}")
    print_cost(log)


def means(run) -> str:
    cells = []
    for metric in RANK_METRICS:
        values = list(metric_values(run, metric).values())
        cells.append(f"{sum(values) / len(values):.2f}")
    return " | ".join(cells)


def no_protect(setup) -> dict:
    """'제11조'를 제·11·조로 쪼개 두는 BM25(품사 고르기는 같음)."""
    docs = [pos_tokens(c.text, protect=False) for c in setup.dense.chunks]
    index = BM25(docs)
    return {i.id: index.search(pos_tokens(i.question, protect=False), 50)
            for i in setup.items}


if __name__ == "__main__":
    main()
