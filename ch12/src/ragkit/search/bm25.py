"""키워드 검색(8장): 한국어 토큰화 + BM25를 직접 짠다.

토큰화 세 가지(뒤로 갈수록 한국어에 맞춤):
  space  띄어쓰기로 자른다("이자는"과 "이자"가 다른 말)
  morph  kiwipiepy 형태소 전부(조사·어미도 남김)
  pos    형태소 중 뜻 있는 품사만 + 조항 번호를 한 덩어리로

BM25(Robertson·Zaragoza 2009 식 3.15)를 단어마다 더한다.
  단어 점수 = IDF × tf / (tf + k1 × (1 − b + b × 길이 / 평균 길이))
  IDF = log(1 + (N − n + 0.5) / (n + 0.5))  (Lucene 식, 음수가 없음)
N은 청크 수, n은 그 단어가 든 청크 수, tf는 청크 안 등장 횟수다.
"""

import math
import re
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
from kiwipiepy import Kiwi

K1 = 1.2  # 단어 빈도가 얼마나 빨리 포화하나
B = 0.75  # 문서 길이를 얼마나 맞추나(0이면 안 맞춤)
TOKENIZERS = ("space", "morph", "pos")

# 남길 품사: 명사(NN*, 의존 명사 NNB 포함)·외국어(SL)·숫자(SN)·
# 한자(SH)·어근(XR)·동사·형용사, 그리고 W_SERIAL(9장에서 더함:
# 계좌·상품 번호, 2026-03-01 같은 날짜를 통째로. 빼면 버려진다)
KEEP = ("NN", "SL", "SN", "SH", "XR", "VV", "VA", "W_SERIAL")
# 한 덩어리로 지킬 것: 제11조·제2항·제3호, ①~⑳, [별표 1], 3.25%.
# 9장에서 질문 쪽 표기도 받는다: '11조 2항'(짝일 때만. '1조 원'과
# 헷갈리지 않게), 대괄호 없는 '별표 1', '3.25 %'·'3.25퍼센트'
PROTECT = re.compile(
    r"제\s?\d+\s?[조항호](?:의\s?\d+)?"
    r"|\d+\s?조(?=\s?\d+\s?항)|(?<=조)\s?\d+\s?항"
    r"|[①-⑳]|\[?별표\s?\d+\]?"
    r"|\d+(?:\.\d+)?\s?(?:%|퍼센트)")
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"


# ---- 토큰화

@cache
def kiwi(user_dict: Path | None = None) -> Kiwi:
    """형태소 분석기(처음 한 번만 만든다). 사용자 사전을 줄 수 있다."""
    analyzer = Kiwi()
    if user_dict is None:
        return analyzer
    try:
        analyzer.load_user_dictionary(str(user_dict))
    except ValueError as e:  # 탭 대신 띄어쓰기로 나눈 줄 등
        raise ValueError(f"사용자 사전 {user_dict}의 형식이 틀렸습니다. "
                         "형태와 품사 사이는 탭 한 칸입니다.\n"
                         f"  {e}") from None
    return analyzer


def space_tokens(text: str) -> list[str]:
    """띄어쓰기로 자른다(영문은 소문자로)."""
    return text.lower().split()


def morph_tokens(text: str, user_dict: Path | None = None) -> list[str]:
    """형태소 전부. '대출이자를' → 대출, 이자, 를."""
    return [t.form.lower() for t in kiwi(user_dict).tokenize(text)]


def pos_tokens(text: str, user_dict: Path | None = None,
               protect: bool = True) -> list[str]:
    """뜻 있는 품사만 남기고, 조항 번호는 쪼개지 않게 먼저 뺀다."""
    kept, rest = [], text
    if protect:
        kept = [protected(m) for m in PROTECT.findall(text)]
        rest = PROTECT.sub(" ", text)
    for t in kiwi(user_dict).tokenize(rest):
        if t.tag.startswith(KEEP):  # VV-R·VA-I 같은 꼬리도 받는다
            kept.append(t.form.lower())
    return kept


def protected(mark: str) -> str:
    """'제 11 조'·'11조' → '제11조', '②' → '제2항',
    '[별표 1]'·'별표 1' → '별표1', '3.25퍼센트' → '3.25%'."""
    if mark in CIRCLED:
        return f"제{CIRCLED.index(mark) + 1}항"
    mark = re.sub(r"[\s\[\]]", "", mark).replace("퍼센트", "%")
    if mark[0].isdigit() and mark[-1] in "조항호":
        return "제" + mark
    return mark


def tokenize(text: str, how: str = "pos",
             user_dict: Path | None = None) -> list[str]:
    if how == "space":
        return space_tokens(text)
    if how == "morph":
        return morph_tokens(text, user_dict)
    if how == "pos":
        return pos_tokens(text, user_dict)
    raise ValueError(f"how는 {', '.join(TOKENIZERS)} 중 하나")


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
