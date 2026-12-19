"""Qdrant 로컬 모드로 갈아 끼우기(12장): 같은 인터페이스 + 버전 필터.

uv run python -m ragkit.labs.qdrant_swap

QdrantStore를 FlatIndex 자리에 넣고 같은 평가 세트·질의 묶음을 돌린다.
버전 필터는 Qdrant 페이로드 조건(version = v1.35, 버전이 없으면
latest = True)으로 건다. 로컬 모드는
안에서 전수 검색을 하므로 결과가 전수와 같아야 한다(같은 목록 수를
센다). HNSW 매개변수(hnsw_ef)를 주면 로컬 모드가 내는 경고도 본다
(qdrant-client는 같은 경고를 프로그램마다 한 번만 낸다).
"""

import warnings

import numpy as np

from ragkit.index.flat import FlatIndex
from ragkit.index.qdrant_store import QdrantStore
from ragkit.labs.fintech import mean_ci, metric_values, print_cost
from ragkit.labs.index_rules import DIM, TIE
from ragkit.labs.index_runs import (
    ann_recall, latency_ms, mb, probe, run_of, search_all,
)
from ragkit.labs.techdocs import evalset_line, prepare


def payload_of(chunk) -> dict:
    return {"version": chunk.meta["version"],
            "latest": chunk.meta["status"] != "superseded"}


def main() -> None:
    setup = prepare()
    print(evalset_line(setup))
    print("[안내] Qdrant 로컬 모드는 질의마다 파이썬으로 전수 검색을 해서 "
          "끝까지 2~3분 걸립니다.", flush=True)
    vectors = setup.corpus.cut(DIM)
    chunks = setup.corpus.chunks
    store = QdrantStore(payloads=[payload_of(c) for c in chunks])
    store.add(vectors)
    flat = FlatIndex()
    flat.add(vectors)
    p = probe(setup)
    exact = search_all(flat, p)
    got, got_scores = search_all(store, p)
    same = np.all(got == exact[0], axis=1)
    ties = np.all(np.abs(got_scores - exact[1]) <= TIE, axis=1)
    print(f"[Qdrant 로컬] 점 {store.size:,}개 {DIM}차원, 페이로드 "
          "version(v1.35·v1.36), latest(최신 버전이면 True)")
    print(f"[같은 결과] 질의 {len(same)}개 중 상위 10 목록이 전수와 같음 "
          f"{int(same.sum())}개, ANN 재현율@10 "
          f"{ann_recall(exact[1], got, vectors, p.queries):.3f}")
    print(f"  다른 {int((~same).sum())}개 중 점수가 자리마다 같은 것(동점"
          f"끼리 순서만 바뀜) {int((~same & ties).sum())}개")
    for index in (flat, store):
        run = run_of(setup, index)
        scores = [mean_ci(list(metric_values(run, m).values()))
                  for m in ("hit@1", "mrr@10")]
        p50, p95 = latency_ms(index, p)
        print(f"  {index.name:<10} Hit@1 {scores[0]}, MRR@10 {scores[1]}"
              f", p50 {p50:.2f}ms, p95 {p95:.2f}ms, 벡터 "
              f"{mb(index.nbytes())}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        QdrantStore(store.client, hnsw_ef=64).search(
            p.queries[0], 10, p.keeps[0])
    for w in caught:
        print(f"[경고] {w.category.__name__}: {w.message}")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
