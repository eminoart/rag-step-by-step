"""누수 검사(부록 ①): 학습 질문이 평가 질문과 사실상 같으면 뺀다.

4장 '평가 세트 누수'의 연장이다. 시험 문제를 미리 보고 공부하면
점수가 올라도 실력이 아니다. 두 가지로 잰다(결과 전에 정한 값).
  글자 n-gram  공백을 뺀 글자 3개씩 묶음의 자카드 유사도 ≥ 0.5
  임베딩       2부 기본 임베딩(Gemini) 코사인 유사도 ≥ 0.90
하나라도 넘으면 그 학습 쌍을 뺀다.
"""

from dataclasses import dataclass

import numpy as np

N = 3  # 글자 n-gram의 n
NGRAM_CUT = 0.5
COSINE_CUT = 0.90


@dataclass(frozen=True)
class Leak:
    pair_id: str
    eval_id: str  # 가장 가까운 평가 문항
    ngram: float
    cosine: float

    @property
    def reason(self) -> str:
        found = []
        if self.ngram >= NGRAM_CUT:
            found.append("글자")
        if self.cosine >= COSINE_CUT:
            found.append("임베딩")
        return "·".join(found)


def grams(text: str, n: int = N) -> set[str]:
    flat = "".join(text.split())
    return {flat[i:i + n] for i in range(len(flat) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def nearest(question: str, vector: np.ndarray, eval_items: list,
            eval_vectors: np.ndarray) -> tuple[int, float, float]:
    """가장 가까운 평가 문항(번호, n-gram, 코사인). 둘 중 큰 쪽 기준."""
    mine = grams(question)
    ngrams = [jaccard(mine, grams(i.question)) for i in eval_items]
    cosines = eval_vectors @ vector
    best = max(range(len(eval_items)),
               key=lambda k: (max(ngrams[k] / NGRAM_CUT,
                                  cosines[k] / COSINE_CUT)))
    return best, ngrams[best], float(cosines[best])


def find_leaks(pairs: list, vectors: np.ndarray, eval_items: list,
               eval_vectors: np.ndarray) -> list[Leak]:
    """기준을 넘은 학습 쌍. vectors·eval_vectors는 길이 1."""
    leaks = []
    for pair, vector in zip(pairs, vectors):
        k, ngram, cosine = nearest(pair.question, vector, eval_items,
                                   eval_vectors)
        if ngram >= NGRAM_CUT or cosine >= COSINE_CUT:
            leaks.append(Leak(pair.id, eval_items[k].id, ngram, cosine))
    return leaks


def drop_leaks(pairs: list, leaks: list[Leak]) -> list:
    caught = {leak.pair_id for leak in leaks}
    return [p for p in pairs if p.id not in caught]
