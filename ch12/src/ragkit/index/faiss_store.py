"""FAISS 인덱스(12장): 직접 짠 것과 같은 인터페이스로 감싼다.

  FaissFlat   IndexFlatIP: 전수 검색(내적)
  FaissIVF    IndexIVFFlat: k-means 군집 + nprobe(기본값 1)
  FaissHNSW   IndexHNSWFlat: M은 꼭 넘긴다(기본값 없음), 거리 기본이
              L2라 METRIC_INNER_PRODUCT를 준다. efSearch 기본값 16
버전 필터는 검색 매개변수의 sel(IDSelectorBitmap)로 검색 안에서 거른다.
메모리는 인덱스를 직렬화한 바이트 수로 잰다.
"""

import faiss
import numpy as np

from ragkit.index.base import Filter


class FaissIndex:
    """세 FAISS 인덱스의 공통 부분: 넣기·검색·메모리."""

    def __init__(self):
        self.index = None

    def make(self, dim: int):
        raise NotImplementedError

    def params(self, selector):
        return faiss.SearchParameters(sel=selector)

    def add(self, vectors: np.ndarray) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.index = self.make(vectors.shape[1])
        if not self.index.is_trained:
            self.index.train(vectors)
        self.index.add(vectors)

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None):
        queries = np.ascontiguousarray(np.atleast_2d(queries), np.float32)
        selector = None
        if keep is not None:
            selector = faiss.IDSelectorBitmap(
                len(keep.mask), faiss.swig_ptr(keep.bits))
        scores, ids = self.index.search(queries, k,
                                        params=self.params(selector))
        return ids, scores

    def nbytes(self) -> int:
        return int(faiss.serialize_index(self.index).nbytes)


class FaissFlat(FaissIndex):
    name = "FAISS 전수"

    def make(self, dim: int):
        return faiss.IndexFlatIP(dim)


class FaissIVF(FaissIndex):
    def __init__(self, nlist: int, nprobe: int = 1):
        super().__init__()
        self.nlist, self.nprobe = nlist, nprobe

    @property
    def name(self) -> str:
        return f"FAISS IVF(nlist {self.nlist}, nprobe {self.nprobe})"

    def make(self, dim: int):
        quantizer = faiss.IndexFlatIP(dim)
        self.quantizer = quantizer  # 파이썬 쪽에서 지우지 않게 쥐고 있음
        return faiss.IndexIVFFlat(quantizer, dim, self.nlist,
                                  faiss.METRIC_INNER_PRODUCT)

    def params(self, selector):
        return faiss.SearchParametersIVF(sel=selector, nprobe=self.nprobe)


class FaissHNSW(FaissIndex):
    def __init__(self, M: int, ef_search: int = 16,
                 ef_construction: int = 40):
        super().__init__()
        self.M, self.ef_search = M, ef_search
        self.ef_construction = ef_construction

    @property
    def name(self) -> str:
        return f"FAISS HNSW(M {self.M}, ef {self.ef_search})"

    def make(self, dim: int):
        index = faiss.IndexHNSWFlat(dim, self.M,
                                    faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = self.ef_construction
        return index

    def params(self, selector):
        return faiss.SearchParametersHNSW(sel=selector,
                                          efSearch=self.ef_search)
