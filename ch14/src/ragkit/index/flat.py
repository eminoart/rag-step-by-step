"""전수 검색 인덱스(12장): 3장 dense_search를 공통 인터페이스에 맞춤.

모든 벡터와 내적한다. 버전 필터는 남기지 않을 청크의 점수를 -inf로
바꾸고 고른다(사전 필터). 정확한 답이라 ANN 재현율의 기준이 된다.
"""

import numpy as np

from ragkit.index.base import Filter, best_k


class FlatIndex:
    def __init__(self, name: str = "전수"):
        self.name = name
        self.vectors = np.empty((0, 0), dtype=np.float32)

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None):
        ids, scores = [], []
        every = np.arange(len(self.vectors))
        for query in np.atleast_2d(queries):
            s = self.vectors @ query
            if keep is not None:
                s = np.where(keep.mask, s, -np.inf)
            found = best_k(every, s, k)
            ids.append(found[0])
            scores.append(found[1])
        return np.array(ids), np.array(scores)

    def nbytes(self) -> int:
        return self.vectors.nbytes
