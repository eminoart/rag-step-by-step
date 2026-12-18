"""HNSW 교육용 단순판과 M·ef 사다리(12장).

uv run python -m ragkit.labs.hnsw_ladder

직접 짠 HNSW(층 고르기·탐욕 탐색·M·ef)로 원리와 재현율을 보고, 속도는
같은 값의 FAISS IndexHNSWFlat으로 잰다. M 16·32, ef 16·64·256,
만들 때 탐색 폭 efConstruction 40(FAISS 기본값). 직접판은 순수 파이썬이라
만들기와 검색이 FAISS보다 아주 느리다(이유는 출력 끝 줄).
"""

import time

from ragkit.index.base import retuned
from ragkit.index.faiss_store import FaissHNSW
from ragkit.index.hnsw import HNSWIndex
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_rules import DIM
from ragkit.labs.index_runs import (
    EF_CONSTRUCTION, EFS, HNSW_M, exact_top, flat768, mb, probe,
)
from ragkit.labs.ivf_ladder import HEAD, row
from ragkit.labs.techdocs import evalset_line, prepare


def layers(index: HNSWIndex) -> str:
    """층마다 점 수: '0층 12,113 · 1층 760 · …'."""
    return " · ".join(f"{n}층 {len(layer):,}"
                      for n, layer in enumerate(index.links))


def build(index, vectors) -> float:
    start = time.perf_counter()
    index.add(vectors)
    return time.perf_counter() - start


def main() -> None:
    setup = prepare()
    print(evalset_line(setup))
    vectors = setup.corpus.cut(DIM)
    p = probe(setup)
    exact = exact_top(vectors, p)
    base = flat768(setup)
    lines = []
    for m in HNSW_M:
        mine = HNSWIndex(m, EF_CONSTRUCTION)
        took = build(mine, vectors)
        theirs = FaissHNSW(m, ef_construction=EF_CONSTRUCTION)
        fast = build(theirs, vectors)
        print(f"[M {m}] 직접판 만들기 {took:.1f}초 · FAISS {fast:.1f}초, "
              f"메모리 {mb(mine.nbytes())} · {mb(theirs.nbytes())}")
        print(f"  층: {layers(mine)}")
        for ef in EFS:
            for index in (retuned(mine, ef_search=ef),
                          retuned(theirs, ef_search=ef)):
                lines.append(row(setup, base, index, p, exact, vectors,
                                 "-"))
    print(f"[사다리] 질의 {len(p.queries)}개(재현율·지연), 평가 세트 "
          f"{len(setup.items)}문항(점수), 차이는 전수 대비 짝 부트스트랩")
    print(HEAD)
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(lines))
    print("  직접판이 느린 까닭: 점 하나를 볼 때마다 파이썬이 힙·집합을 "
          "다룬다(FAISS는 C++, 이웃 거리를 한꺼번에 계산)")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
