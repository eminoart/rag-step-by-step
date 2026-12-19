"""질문 하나를 세 가지로 고쳐 묻기(10장): 재작성·멀티쿼리·HyDE.

uv run python -m ragkit.labs.rewrite_query
uv run python -m ragkit.labs.rewrite_query --id f029

평가 세트 문항 하나(기본 f099)를 세 방법으로 바꾼 글과, 그 글로 찾은
상위 3개, 질문 하나에 더 든 시간(API 왕복)·비용을 찍는다.
cache/ch10-query.jsonl에서 재생한다(키 없이 됨).
"""

import argparse

from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs, print_cost
from ragkit.labs.keyword import prepare
from ragkit.labs.transform_runs import KINDS, embedder, ranked_by
from ragkit.query import QueryTransformer

TOP = 3


def main() -> None:
    args = parse_args()
    log = costs()
    setup = prepare(log)
    item = next((i for i in setup.items if i.id == args.id), None)
    if item is None:
        raise SystemExit(f"평가 세트에 없는 문항: {args.id}")
    titles = setup.dense.titles()
    chunks = setup.dense.chunks
    gold = sorted({e.doc_id for e in item.evidence})
    print(f"[질문] {item.id} {item.question}")
    print(f"  정답 근거: {', '.join(gold) or '없음(답 없는 문항)'}")
    n = setup.items.index(item)
    first = ranked_by(setup.dense.vectors, setup.queries[n][None, :])
    show("벡터 검색(질문 그대로)", first, chunks, titles, gold)
    with friendly_errors():
        for kind, name in KINDS.items():
            tf = QueryTransformer(kind, embedder(log), log)
            done = tf.transform(item.question)
            print(f"\n[{name}] 더 든 시간 {done.seconds:.2f}초, "
                  f"${done.usd:.6f}")
            for text in done.texts:
                print(f"  → {text}")
            found = ranked_by(setup.dense.vectors, done.vectors)
            show(name, found, chunks, titles, gold)
    print_cost(log)


def parse_args():
    p = argparse.ArgumentParser(description="10장 질문 고쳐 묻기 한 문항")
    p.add_argument("--id", default="f099", help="평가 세트 문항 id")
    return p.parse_args()


def show(name: str, ranked, chunks, titles, gold) -> None:
    print(f"  {name} 상위 {TOP}:")
    for r, (k, _) in enumerate(ranked[:TOP], 1):
        doc = chunks[k].doc_id
        mark = " ← 정답 문서" if doc in gold else ""
        print(f"    {r}. {doc} {titles[doc]}{mark}")


if __name__ == "__main__":
    main()
