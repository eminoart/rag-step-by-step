"""학습 쌍 만들기(부록 ①): 청크마다 그 청크로 답할 질문 3개.

평가 세트와 같은 문서(2부 기본 청크 124개)에서 만든다(8일차 결정 9).
그래서 점수는 '같은 문서에 맞춘 점수'다. 새 문서에도 통하는지는
이 실습이 재지 않는다. 평가 질문과 겹치는 쌍은 leak.py가 뺀다.
"""

import json
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.config import SYNTH_MODEL
from ragkit.cost import CostLog
from ragkit.labs.common import cached_gemini
from ragkit.llm import GeminiLLM

CACHE = "ch11-pairs"
PER_CHUNK = 3  # 청크마다 만들 질문 수

PROMPT = """\
아래는 여울페이 문서 「{title}」의 한 조각입니다.
이 조각만 읽고 답할 수 있는 고객 질문 {n}개를 만드세요.
- 질문마다 서로 다른 내용을 묻습니다.
- 하나는 앱 채팅에 쓰듯 편한 말투로 씁니다.
- 조각의 문장을 그대로 베끼지 말고 고객이 쓸 말로 바꿉니다.
- 답은 쓰지 말고 JSON 배열 하나로만 냅니다: ["질문", ...]

[조각]
{text}"""


@dataclass(frozen=True)
class Pair:
    id: str  # 청크 번호-질문 번호(예: c012-1)
    question: str
    chunk: int  # 2부 기본 청크 목록에서의 번호(정답 청크)
    doc_id: str


def pair_llm(log: CostLog) -> CachedLLM:
    """합성 모델(4장 평가 세트와 같은 gemini-3.8-flash, 생각 low)."""
    llm = GeminiLLM(SYNTH_MODEL, gen_config={
        "thinking_config": {"thinking_level": "low"},
        "response_mime_type": "application/json",
    })
    return cached_gemini(CACHE, llm, log)


def build_prompt(title: str, text: str) -> str:
    return PROMPT.format(title=title, n=PER_CHUNK, text=text.strip())


def parse_questions(text: str) -> list[str]:
    """JSON 배열의 글만 꺼낸다. 깨졌으면 빈 목록(그 청크는 건너뜀)."""
    try:
        found = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(found, list):
        return []
    questions = [q.strip() for q in found if isinstance(q, str)]
    return [q for q in questions if q][:PER_CHUNK]


def make_pairs(llm: CachedLLM, chunks: list,
               titles: dict[str, str]) -> list[Pair]:
    """청크마다 한 번 부른다(캐시에 있으면 재생)."""
    pairs = []
    for n, chunk in enumerate(chunks):
        prompt = build_prompt(titles[chunk.doc_id], chunk.text)
        found = parse_questions(llm.generate(prompt).text)
        pairs += [Pair(f"c{n:03d}-{k}", q, n, chunk.doc_id)
                  for k, q in enumerate(found, 1)]
    return pairs
