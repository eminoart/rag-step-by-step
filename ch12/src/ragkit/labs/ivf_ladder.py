"""IVF 직접 짜기와 nprobe 사다리(12장).

uv run python -m ragkit.labs.ivf_ladder
uv run python -m ragkit.labs.ivf_ladder --scaled 100000   # 속도만 견줌

청크 벡터(768차원)를 k-means로 √N개 군집에 나누고, 질문마다 가까운
군집 nprobe개(1·4·16·64)만 본다. 같은 값으로 FAISS IndexIVFFlat도
돌려 재현율·평가 세트 점수·지연을 견준다. 기준은 버전 필터 + 전수.
"""

import argparse
import time

import numpy as np

from ragkit.index.base import retuned
from ragkit.index.faiss_store import FaissIVF
from ragkit.index.flat import FlatIndex
from ragkit.index.ivf import IVFIndex
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_rules import DIM
from ragkit.labs.index_runs import (
    NPROBES, ann_recall, eval_diffs, exact_top, flat768, latency_ms,
    nlist_for, probe, run_of, scaled, scaled_probe, search_all,
)
from ragkit.labs.techdocs import evalset_line, prepare

HEAD = ("| 칸 | 본 벡터 | ANN 재현율@10 | Hit@1 | MRR@10 | Hit@1 차이 "
        "| MRR@10 차이 | p50 ms | p95 ms |")


def scanned(ivf: IVFIndex, p) -> float:
    """질문마다 본 벡터 수 / 전체(군집 크기의 합)."""
    sizes = np.diff(ivf.starts)
    seen = [sizes[ivf.probe(q)].sum() for q in p.queries]
    return float(np.mean(seen)) / ivf.starts[-1]


def row(setup, base, index, p, exact, vectors, seen: str) -> str:
    ids, _ = search_all(index, p)
    recall = ann_recall(exact[1], ids, vectors, p.queries)
    d = eval_diffs(setup, base, run_of(setup, index))
    p50, p95 = latency_ms(index, p)
    return (f"| {index.name} | {seen} | {recall:.3f} | "
            f"{d['hit@1'][0]:.2f} | {d['mrr@10'][0]:.2f} | "
            f"{d['hit@1'][1]:+.2f} [{d['hit@1'][2]:+.2f}, "
            f"{d['hit@1'][3]:+.2f}] | {d['mrr@10'][1]:+.2f} "
            f"[{d['mrr@10'][2]:+.2f}, {d['mrr@10'][3]:+.2f}] | "
            f"{p50:.2f} | {p95:.2f} |")


def real_size(setup) -> None:
    print(evalset_line(setup))
    vectors = setup.corpus.cut(DIM)
    p = probe(setup)
    exact = exact_top(vectors, p)
    base = flat768(setup)
    nlist = nlist_for(len(vectors))
    start = time.perf_counter()
    mine = IVFIndex(nlist)
    mine.add(vectors)
    took = time.perf_counter() - start
    sizes = np.diff(mine.starts)
    print(f"[IVF 직접] {len(vectors):,}개 {DIM}차원, nlist {nlist}(√N), "
          f"k-means 25번 + 배정 {took:.1f}초, 군집 크기 최소 "
          f"{sizes.min()}·중앙 {int(np.median(sizes))}·최대 {sizes.max()}")
    faiss_ivf = FaissIVF(nlist)
    faiss_ivf.add(vectors)
    flat = FlatIndex(f"전수 {DIM}")
    flat.add(vectors)
    print(f"[사다리] 질의 {len(p.queries)}개(재현율·지연), 평가 세트 "
          f"{len(setup.items)}문항(점수), 차이는 전수 대비 짝 부트스트랩")
    print(HEAD)
    print("|---|---|---|---|---|---|---|---|---|")
    print(row(setup, base, flat, p, exact, vectors, "100%"))
    for n in NPROBES:
        tuned = retuned(mine, nprobe=n)
        print(row(setup, base, tuned, p, exact, vectors,
                  f"{scanned(tuned, p):.0%}"))
    for n in NPROBES:
        print(row(setup, base, retuned(faiss_ivf, nprobe=n), p, exact,
                  vectors, "-"))


def speed_only(setup, size: int) -> None:
    """늘린 벡터로 직접판과 FAISS의 속도만(재현율은 재지 않음)."""
    vectors = scaled(setup.corpus.cut(DIM), size)
    p = scaled_probe(setup, probe(setup), size)
    nlist = nlist_for(size)
    print(f"[속도만] 늘린 벡터 {size:,}개, nlist {nlist}")
    for index in (IVFIndex(nlist), FaissIVF(nlist)):
        start = time.perf_counter()
        index.add(vectors)
        took = time.perf_counter() - start
        for n in NPROBES:
            p50, p95 = latency_ms(retuned(index, nprobe=n), p)
            print(f"  {retuned(index, nprobe=n).name:<31} 만들기 "
                  f"{took:5.1f}초  p50 {p50:6.2f}  p95 {p95:6.2f} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="IVF 사다리")
    parser.add_argument("--scaled", type=int, default=0,
                        help="늘린 벡터 수(속도만 견줌)")
    args = parser.parse_args()
    setup = prepare()
    if args.scaled:
        speed_only(setup, args.scaled)
    else:
        real_size(setup)
    print_cost(setup.log)


if __name__ == "__main__":
    main()
