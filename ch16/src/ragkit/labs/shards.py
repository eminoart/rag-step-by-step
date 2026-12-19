"""인덱스를 나누면(12장 마지막 절): 넷으로 나눠 찾고 상위 k를 합친다.

uv run python -m ragkit.labs.shards

청크를 차례대로 4묶음으로 나눠 묶음마다 FAISS 인덱스를 만든다. 질문이
오면 묶음마다 상위 10개를 찾고, 40개를 점수로 다시 줄 세워 10개를
남긴다. 전수(IndexFlatIP)와 HNSW(M 32, ef 64) 두 가지로, 하나짜리
인덱스와 재현율·지연을 견준다. 묶음 넷은 차례로 찾는다(한 장비 안).
"""

import numpy as np

from ragkit.index.base import Filter, best_k
from ragkit.index.faiss_store import FaissFlat, FaissHNSW
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_rules import DIM
from ragkit.labs.index_runs import (
    EF_CONSTRUCTION, ann_recall, exact_top, latency_ms, probe, search_all,
)
from ragkit.labs.techdocs import prepare

PARTS = 4


class Sharded:
    """묶음마다 인덱스 하나. 번호는 전체 번호로 되돌려 합친다."""

    def __init__(self, make, parts: int = PARTS):
        self.make, self.parts = make, parts
        self.name = f"{make().name} × {parts}"
        self.cut = {}  # (필터 이름, 묶음 시작) → 그 묶음 몫의 필터

    def add(self, vectors: np.ndarray) -> None:
        bounds = np.linspace(0, len(vectors), self.parts + 1).astype(int)
        self.shards = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            shard = self.make()
            shard.add(vectors[start:end])
            self.shards.append((start, end, shard))

    def search(self, queries, k: int, keep: Filter | None = None):
        ids, scores = [], []
        for query in np.atleast_2d(queries):
            found_ids, found_scores = [], []
            for start, end, shard in self.shards:
                i, s = shard.search(query, k, self.part(keep, start, end))
                ok = i[0] >= 0
                found_ids.append(i[0][ok] + start)
                found_scores.append(s[0][ok])
            top = best_k(np.concatenate(found_ids),
                         np.concatenate(found_scores), k)
            ids.append(top[0])
            scores.append(top[1])
        return np.array(ids), np.array(scores)

    def part(self, keep: Filter | None, start: int, end: int):
        if keep is None:
            return None
        key = (keep.name, start)
        if key not in self.cut:
            self.cut[key] = Filter(keep.mask[start:end], keep.version)
        return self.cut[key]

    def nbytes(self) -> int:
        return sum(shard.nbytes() for _, _, shard in self.shards)


def hnsw_64() -> FaissHNSW:
    return FaissHNSW(32, 64, EF_CONSTRUCTION)


def main() -> None:
    setup = prepare()
    vectors = setup.corpus.cut(DIM)
    p = probe(setup)
    exact = exact_top(vectors, p)
    print(f"[나누기] {len(vectors):,}개를 {PARTS}묶음(묶음마다 약 "
          f"{len(vectors) // PARTS:,}개), 묶음마다 상위 10 → 합쳐 10")
    print("| 칸 | ANN 재현율@10 | p50 ms | p95 ms |")
    print("|---|---|---|---|")
    for index in (FaissFlat(), Sharded(FaissFlat), hnsw_64(),
                  Sharded(hnsw_64)):
        index.add(vectors)
        ids, _ = search_all(index, p)
        recall = ann_recall(exact[1], ids, vectors, p.queries)
        p50, p95 = latency_ms(index, p)
        print(f"| {index.name} | {recall:.3f} | {p50:.2f} | {p95:.2f} |")
    print("  버전 필터는 묶음마다 그 묶음 몫의 마스크로 건다")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
