"""답 캐시 두 층(13장): 같은 질문이 또 오면 파이프라인을 건너뛴다.

0장 응답 캐시(cache.py)는 'API에 보낸 요청'이 같을 때 쓰는 개발용
캐시다. 여기 두 층은 '사용자 질문'에 답을 돌려주는 운영용 캐시다.

  정확 일치 캐시  키 = 정규화한 질문 글 + 파이프라인 설정 해시
  의미 캐시       질의 벡터의 코사인 유사도가 임계값 이상이면 적중
                  (벡터는 길이 1이라 내적 = 코사인, 1이면 같은 방향)

scope_of를 주면 그 값이 같은 항목끼리만 비교한다. 13장은 질문 속
버전(version_of)을 넣어 버전이 다르면 적중하지 않게 고친다.
"""

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np


def normalize_question(question: str) -> str:
    """글자 모양(NFKC)·대소문자·띄어쓰기·끝 문장부호를 맞춘다."""
    text = unicodedata.normalize("NFKC", question).lower()
    text = " ".join(text.split())
    return re.sub(r"[\s?.!]+$", "", text)


@dataclass
class Entry:
    """캐시에 넣은 답 하나(누가 처음 물었는지 함께 둔다)."""

    source: str  # 처음 물은 질의 id
    answer: object  # 돌려줄 답(13장은 generate.Answer)


class ExactCache:
    def __init__(self, config: str):
        self.config = config  # 설정이 바뀌면 키가 바뀐다
        self.store: dict[str, Entry] = {}

    def key(self, question: str) -> str:
        text = self.config + "\n" + normalize_question(question)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, question: str) -> Entry | None:
        return self.store.get(self.key(question))

    def put(self, question: str, entry: Entry) -> None:
        self.store.setdefault(self.key(question), entry)


@dataclass
class Hit:
    entry: Entry
    similarity: float


@dataclass
class SemanticCache:
    threshold: float  # 코사인 유사도 하한(이 값 이상이면 적중)
    config: str
    scope_of: object = None  # 질문 → 범위 값(None이면 범위 없음)
    vectors: dict = field(default_factory=dict)  # 범위 → 벡터 목록
    entries: dict = field(default_factory=dict)  # 범위 → Entry 목록

    def scope(self, question: str) -> tuple:
        extra = self.scope_of(question) if self.scope_of else None
        return (self.config, extra)

    def get(self, question: str, vector: np.ndarray) -> Hit | None:
        """가장 가까운 항목이 임계값 이상이면 그 항목."""
        scope = self.scope(question)
        if not self.vectors.get(scope):
            return None
        sims = np.array(self.vectors[scope]) @ vector
        best = int(np.argmax(sims))
        if sims[best] < self.threshold:
            return None
        return Hit(self.entries[scope][best], float(sims[best]))

    def put(self, question: str, vector: np.ndarray,
            entry: Entry) -> None:
        scope = self.scope(question)
        self.vectors.setdefault(scope, []).append(vector)
        self.entries.setdefault(scope, []).append(entry)
