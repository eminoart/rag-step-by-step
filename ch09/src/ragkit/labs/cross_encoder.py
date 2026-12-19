"""바이 인코더와 크로스 인코더를 한 질문으로 나란히(9장).

uv sync --locked --group open
uv run python -m ragkit.labs.cross_encoder          # 캐시 재생
uv run python -m ragkit.labs.cross_encoder --live   # 리랭커 A를 직접

8장 첫 장면의 f089(체크카드 질문에 형제 상품이 1위)를 다시 본다.
하이브리드 RRF 상위 10개마다 벡터 검색 점수(질문 벡터·청크 벡터의 내적)와
리랭커 A 점수(질문과 청크를 함께 읽음)를 찍고, A 점수로 다시 줄 세운다.
끝에 '청크 전부를 크로스 인코더로 읽으면' 몇 쌍인지 센다.
"""

import argparse

from ragkit.labs.article_split import first_rank
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs
from ragkit.labs.keyword import as_run, prepare
from ragkit.labs.rerank_runs import POOLS, candidates
from ragkit.rerank import SMALL, Reranker

QUESTION = "f089"
SHOW = 10


def main() -> None:
    p = argparse.ArgumentParser(description="9장 크로스 인코더 맛보기")
    p.add_argument("--live", action="store_true")
    live = p.parse_args().live
    setup = prepare(costs())
    item = next(i for i in setup.items if i.id == QUESTION)
    query = setup.queries[setup.items.index(item)]
    chunks, gold = setup.dense.chunks, {e.doc_id for e in item.evidence}
    pool = candidates(setup)[item.id][:SHOW]
    ranker = Reranker(SMALL, live=live)
    with friendly_errors():
        new, scored = ranker.rerank(item.question, pool, chunks)
    after = {n: rank for rank, (n, _) in enumerate(new, 1)}
    print(f"[질문] {item.id} {item.question}")
    print(f"  정답 문서 {', '.join(sorted(gold))}")
    print("| RRF 순위 | 청크 | 벡터 점수 | A 점수 | A 순위 |")
    print("|---|---|---|---|---|")
    for rank, (n, _) in enumerate(pool, 1):
        c = chunks[n]
        mark = " (정답)" if c.doc_id in gold else ""
        dense = float(setup.dense.vectors[n] @ query)
        a = scored.scores[rank - 1]
        print(f"| {rank} | {c.doc_id} {first_line(c.text)}{mark} | "
              f"{dense:.3f} | {a:.2f} | {after[n]} |")
    before = first_rank(as_run(setup, "RRF", {item.id: pool}), item)
    later = first_rank(as_run(setup, "A", {item.id: new}), item)
    print(f"  정답 근거 순위: RRF {before} → A {later}, 다시 고르는 데 "
          f"{scored.seconds:.2f}초({scored.device})")
    if ranker.load_seconds is not None:  # 이번 실행에 모델을 불렀으면
        print(f"  리랭커 A 불러오기 {ranker.load_seconds}초(첫 실행은 "
              "내려받기 포함)")
    count(setup)


def first_line(text: str) -> str:
    return text.splitlines()[0][:24]


def count(setup) -> None:
    """크로스 인코더는 질문마다 (질문, 청크) 쌍을 하나씩 읽는다."""
    n_q, n_c = len(setup.items), len(setup.dense.chunks)
    print(f"[계산량] 질문 {n_q}개 × 청크 {n_c}개 = {n_q * n_c:,}쌍"
          f"(처음부터 크로스 인코더로 찾으면)")
    for n in POOLS:
        print(f"  후보 {n}개만 다시 고르면 {n_q * n:,}쌍"
              f"(질문당 {n}쌍, 청크의 {n / n_c:.0%})")


if __name__ == "__main__":
    main()
