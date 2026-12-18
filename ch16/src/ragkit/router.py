"""질문 분류 라우터(15장 보고용 칸, 12일차 결정 10).

Adaptive RAG(Jeong 외, 2024)처럼 질문마다 검색 횟수를 고른다. 이 책은
작은 분류 모델을 학습하지 않고 답 모델(gemini-3.5-flash-lite)을 한 번
불러 라벨 하나를 받는다. 라벨에 따라 이미 돌린 칸으로 보낸다.

  단순      → 기본 RAG(검색 1번)
  다중 홉   → 에이전트(검색 여러 번)
  답 없음   → 기본 RAG(거절은 그 칸의 거절 규칙에 맡긴다)

판정 칸이 아니다. labs/ch15_rules.py(커밋 760ddc05)를 결과 전에 고정한
뒤에 작가 결정으로 더한 칸이라 판정 표에는 '보고용(판정 밖)'으로만
찍는다. 이 파일(분류 프롬프트·라벨·경로)은 분류를 돌리기 전에 고정했다.
"""

import json

from ragkit.cache import CachedLLM
from ragkit.labs import ch15_rules as rules

SIMPLE, MULTI, NONE = "단순", "다중 홉", "답 없음"
LABELS = (SIMPLE, MULTI, NONE)
ROUTES = {SIMPLE: rules.BASELINE, MULTI: rules.AGENT,
          NONE: rules.BASELINE}
FALLBACK = SIMPLE  # 라벨을 못 읽으면 가장 싼 경로

ROUTER_SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": list(LABELS)}},
    "required": ["label"],
}


def router_config() -> dict:
    return {"response_mime_type": "application/json",
            "response_json_schema": ROUTER_SCHEMA}


ROUTER_PROMPT = """\
아래 질문을 근로기준법·시행령·시행규칙으로 답하려고 합니다. 법령을
찾아보기 전에, 질문이 어떤 종류인지 하나만 고릅니다.

- 단순: 조문 하나를 찾으면 답할 수 있다
- 다중 홉: 두 조문 이상을 이어 봐야 답할 수 있다(예: 법이 '대통령령으로
  정하는' 것을 시행령에서 찾아야 함, '제N조에 따른'을 따라가야 함,
  요건과 효과·벌칙이 다른 조문에 있음)
- 답 없음: 근로기준법·시행령·시행규칙에는 답이 없다(다른 법이나 회사
  사정에 달린 질문 등)

label에 '단순', '다중 홉', '답 없음' 가운데 하나만 넣습니다.

[질문]
{question}"""


def read_label(raw: str) -> str:
    try:
        label = json.loads(raw).get("label")
    except (ValueError, AttributeError):
        return FALLBACK
    return label if label in LABELS else FALLBACK


def classify(llm: CachedLLM, question: str) -> str:
    """질문 하나 → 라벨(모델 호출 한 번)."""
    if llm.gen_config != router_config():
        raise ValueError("라우터용 gen_config가 아닙니다")
    raw = llm.generate(ROUTER_PROMPT.format(question=question)).text
    return read_label(raw)


def route(label: str) -> str:
    """라벨 → 답을 가져올 칸 이름."""
    return ROUTES[label]
