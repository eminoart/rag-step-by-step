"""검색 패키지(8장에서 나눔): 벡터 검색·키워드 검색·섞기.

  dense   numpy 전수 검색(3장 search.py를 옮김)
  bm25    한국어 토큰화 + BM25(역색인을 직접 짬)
  hybrid  두 순위를 섞기(RRF)와 점수를 섞기(가중합)

3장부터 쓰던 `from ragkit.search import normalize`는 그대로 된다.
"""

from ragkit.search.dense import dense_search, normalize, top_k

__all__ = ["dense_search", "normalize", "top_k"]
