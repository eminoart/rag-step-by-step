"""인덱스 공통 인터페이스(12장): 전수·IVF·HNSW·FAISS·Qdrant가 같은 모양.

  add(vectors)              길이 1로 맞춘 벡터를 넣는다(번호는 넣은 차례)
  search(queries, k, keep)  질문마다 상위 k개의 (번호, 점수). 모자라면 -1
  nbytes()                  인덱스가 차지하는 메모리(바이트, 대략)

keep(버전 필터)을 주면 그 청크만 결과에 넣는다. 검색 '안에서' 거른다
(사전 필터). 검색한 뒤에 거르면(사후 필터) 결과가 k개보다 적어진다.
권한(access.py)도 같은 keep에 AND로 더해 검색 안에서 거른다(narrowed).
"""

import copy
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol

import numpy as np

MISSING = -1  # 결과가 k개보다 적을 때 빈자리 번호(FAISS와 같음)
LATEST = "latest"  # 버전을 말하지 않은 질문: 최신 버전만(Filter.name)


@dataclass(eq=False)
class Filter:
    """남길 청크 표시. mask[i]가 참이면 i번을 남긴다.
    version·name·groups는 Qdrant처럼 페이로드로 거르는 저장소가 쓴다."""

    mask: np.ndarray
    version: str | None = None
    name: str = field(default="")
    groups: frozenset[str] | None = None  # 권한: 볼 수 있는 공개 범위

    @cached_property
    def ids(self) -> np.ndarray:
        return np.flatnonzero(self.mask).astype(np.int64)

    @cached_property
    def bits(self) -> np.ndarray:
        """FAISS IDSelectorBitmap용: i번 = bits[i // 8]의 (i % 8)번째 비트."""
        return np.packbits(self.mask, bitorder="little")


def narrowed(keep: Filter, allowed: np.ndarray,
             groups: frozenset[str]) -> Filter:
    """버전 필터에 권한을 AND로 더한 새 필터(둘 다 맞는 청크만 남김)."""
    return Filter(keep.mask & allowed, keep.version, keep.name,
                  frozenset(groups))


class VectorIndex(Protocol):
    name: str

    def add(self, vectors: np.ndarray) -> None: ...

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None
               ) -> tuple[np.ndarray, np.ndarray]: ...

    def nbytes(self) -> int: ...


def best_k(ids: np.ndarray, scores: np.ndarray, k: int
           ) -> tuple[np.ndarray, np.ndarray]:
    """후보 (번호, 점수)에서 점수가 큰 k개. 모자라면 -1로 채운다."""
    out_ids = np.full(k, MISSING, dtype=np.int64)
    out_scores = np.full(k, -np.inf, dtype=np.float32)
    n = min(k, len(ids))
    if n:
        top = np.argpartition(-scores, n - 1)[:n]
        top = top[np.argsort(-scores[top], kind="stable")]
        out_ids[:n], out_scores[:n] = ids[top], scores[top]
    out_ids[~np.isfinite(out_scores)] = MISSING  # 필터로 지운 자리
    return out_ids, out_scores


def retuned(index, **changes):
    """만든 인덱스는 그대로 두고 검색 매개변수만 바꾼 사본
    (nprobe·ef_search처럼 다시 만들 필요가 없는 값)."""
    other = copy.copy(index)
    for key, value in changes.items():
        setattr(other, key, value)
    return other
