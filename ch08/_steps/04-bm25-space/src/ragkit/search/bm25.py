"""키워드 검색(8장): BM25를 직접 짠다. 이 단계는 띄어쓰기로만 자른다.

BM25(Robertson·Zaragoza 2009 식 3.15)를 단어마다 더한다.
  단어 점수 = IDF × tf / (tf + k1 × (1 − b + b × 길이 / 평균 길이))
  IDF = log(1 + (N − n + 0.5) / (n + 0.5))  (Lucene 식, 음수가 없음)
N은 청크 수, n은 그 단어가 든 청크 수, tf는 청크 안 등장 횟수다.
"""

import math
from collections import Counter

import numpy as np

K1 = 1.2  # 단어 빈도가 얼마나 빨리 포화하나
B = 0.75  # 문서 길이를 얼마나 맞추나(0이면 안 맞춤)


# ---- 토큰화

def space_tokens(text: str) -> list[str]:
    """띄어쓰기로 자른다(영문은 소문자로)."""
    return text.lower().split()


# ---- BM25

def inverted_index(docs: list[list[str]]) -> dict[str, dict[int, int]]:
    """역색인: 단어 → {청크 번호: 그 청크에 나온 횟수}."""
    index: dict[str, dict[int, int]] = {}
    for n, tokens in enumerate(docs):
        for term, tf in Counter(tokens).items():
            index.setdefault(term, {})[n] = tf
    return index


def idf(n_docs: int, n_with: int) -> float:
    """드문 단어일수록 크다. 모든 청크에 나와도 0보다 크다."""
    return math.log(1 + (n_docs - n_with + 0.5) / (n_with + 0.5))


class BM25:
    """토큰 목록들로 만든 BM25 색인. scores는 청크마다 점수."""

    def __init__(self, docs: list[list[str]], k1: float = K1,
                 b: float = B):
        self.k1, self.b = k1, b
        self.index = inverted_index(docs)
        self.lengths = np.array([len(d) for d in docs], dtype=float)
        self.avg_length = self.lengths.mean()

    def term_score(self, term: str) -> np.ndarray:
        """단어 하나가 청크마다 주는 점수(없으면 0)."""
        out = np.zeros(len(self.lengths))
        postings = self.index.get(term, {})
        weight = idf(len(self.lengths), len(postings))
        for n, tf in postings.items():
            fit = 1 - self.b + self.b * self.lengths[n] / self.avg_length
            out[n] = weight * tf / (tf + self.k1 * fit)
        return out

    def scores(self, query: list[str]) -> np.ndarray:
        """질문 단어마다 더한다(같은 단어가 두 번 나와도 한 번)."""
        total = np.zeros(len(self.lengths))
        for term in dict.fromkeys(query):
            total += self.term_score(term)
        return total

    def search(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """점수가 0보다 큰 청크 중 상위 k개의 (번호, 점수)."""
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [(int(n), float(scores[n])) for n in order if scores[n] > 0]
