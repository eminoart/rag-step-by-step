"""IVF 직접 짜기(12장): 군집으로 나눠 두고 가까운 군집 몇 개만 본다.

  1) k-means로 벡터를 nlist개 군집으로 나눈다(중심 = 군집의 평균 방향)
  2) 군집마다 그 군집 벡터의 번호 목록을 둔다(역파일, inverted file)
  3) 질문이 오면 중심과만 먼저 내적해 가까운 군집 nprobe개를 고르고,
     그 군집 안의 벡터만 전수로 잰다

nprobe = nlist면 모든 군집을 보므로 전수 검색과 같은 답이 나온다.
k-means는 FAISS와 같은 규칙을 따른다: 25번 반복, 군집당 학습 점은
39~256개(넘으면 표본을 뽑는다). 거리는 내적(길이 1끼리 = 코사인).
"""

import numpy as np

from ragkit.index.base import Filter, best_k
from ragkit.search import normalize

ITERATIONS = 25
MIN_POINTS = 39  # 군집당 학습 점이 이보다 적으면 경고(FAISS와 같음)
MAX_POINTS = 256  # 군집당 이보다 많으면 표본만 쓴다
BATCH = 20_000  # 한 번에 군집을 배정할 행 수(메모리 아끼기)


def assign(vectors: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """벡터마다 가장 가까운(내적이 큰) 중심 번호."""
    out = np.empty(len(vectors), dtype=np.int64)
    for i in range(0, len(vectors), BATCH):
        out[i:i + BATCH] = np.argmax(vectors[i:i + BATCH] @ centroids.T,
                                     axis=1)
    return out


def kmeans(vectors: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """중심 k개(길이 1). 빈 군집은 앞 중심을 그대로 둔다."""
    rng = np.random.default_rng(seed)
    n = len(vectors)
    if n < k * MIN_POINTS:
        print(f"  [경고] 학습 점 {n:,}개로 군집 {k}개: 군집당 "
              f"{MIN_POINTS}개 이상(={k * MIN_POINTS:,}) 권장")
    if n > k * MAX_POINTS:
        vectors = vectors[rng.choice(n, k * MAX_POINTS, replace=False)]
    centroids = vectors[rng.choice(len(vectors), k, replace=False)]
    for _ in range(ITERATIONS):
        labels = assign(vectors, centroids)
        centroids = new_centers(vectors, labels, centroids)
    return centroids


def new_centers(vectors, labels, old) -> np.ndarray:
    """군집마다 벡터를 더해 길이 1로. 군집 차례로 줄 세운 뒤
    np.add.reduceat으로 구간마다 한 번에 더한다."""
    sizes = np.bincount(labels, minlength=len(old))
    filled = sizes > 0
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])[filled]
    order = np.argsort(labels, kind="stable")
    sums = np.add.reduceat(vectors[order], starts, axis=0)
    centers = old.copy()
    centers[filled] = normalize(sums)
    return centers


class IVFIndex:
    def __init__(self, nlist: int, nprobe: int = 1, seed: int = 0):
        self.nlist, self.nprobe, self.seed = nlist, nprobe, seed

    @property
    def name(self) -> str:
        return f"IVF 직접(nlist {self.nlist}, nprobe {self.nprobe})"

    def add(self, vectors: np.ndarray) -> None:
        self.centroids = kmeans(vectors, self.nlist, self.seed)
        labels = assign(vectors, self.centroids)
        # 군집 차례로 줄 세워 한 덩어리로(군집 c = starts[c]:starts[c+1])
        self.order = np.argsort(labels, kind="stable")
        self.packed = np.ascontiguousarray(vectors[self.order])
        sizes = np.bincount(labels, minlength=self.nlist)
        self.starts = np.concatenate([[0], np.cumsum(sizes)])

    def probe(self, query: np.ndarray) -> np.ndarray:
        """가까운 군집 nprobe개의 번호."""
        near = self.centroids @ query
        return np.argsort(-near)[:self.nprobe]

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None):
        ids, scores = [], []
        for query in np.atleast_2d(queries):
            rows = np.concatenate([
                np.arange(self.starts[c], self.starts[c + 1])
                for c in self.probe(query)])
            found = self.order[rows]
            if keep is not None:  # 사전 필터: 군집 안에서 거른다
                ok = keep.mask[found]
                rows, found = rows[ok], found[ok]
            # packed[rows]는 볼 벡터를 질문마다 통째로 복사한다
            # (직접판이 FAISS보다 느린 까닭 하나)
            top = best_k(found, self.packed[rows] @ query, k)
            ids.append(top[0])
            scores.append(top[1])
        return np.array(ids), np.array(scores)

    def nbytes(self) -> int:
        return (self.packed.nbytes + self.order.nbytes
                + self.centroids.nbytes + self.starts.nbytes)
