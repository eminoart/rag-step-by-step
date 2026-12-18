"""numpy 전수 검색(3장): 길이를 1로 맞추고, 내적하고, 상위 k개.

3장의 search.py를 8장에서 search/dense.py로 옮겼다.

길이가 1인 벡터끼리는 내적이 곧 코사인 유사도다.
문서 벡터는 색인을 만들 때 한 번만 정규화해 두고,
질문이 올 때마다 행렬 곱 한 번으로 모든 청크의 점수를 낸다.
"""

import numpy as np


def normalize(vectors) -> np.ndarray:
    """행마다 길이를 1로 맞춘다. 길이가 0인 행은 그대로 둔다."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """점수가 큰 k개의 위치를 큰 것부터 돌려준다."""
    k = min(k, len(scores))
    # 큰 k개를 앞으로 모은다. 그 k개끼리의 순서는 보장되지 않는다
    best = np.argpartition(-scores, k - 1)[:k]
    return best[np.argsort(-scores[best])]


def dense_search(
    query: np.ndarray, matrix: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """전수 검색: 모든 행과 내적한 뒤 상위 k개의 (위치, 점수)."""
    scores = matrix @ query
    best = top_k(scores, k)
    return best, scores[best]
