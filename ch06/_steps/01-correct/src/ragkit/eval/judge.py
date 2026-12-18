"""LLM 채점기(6장) 1단계: 정답성만.

채점 모델은 답변 모델과 다르다(config.JUDGE_MODEL). 기대 답과 견줘
맞음/틀림을 묻는다(부분 정답은 틀림). 채점 이유를 먼저 쓰게 한다.
"""

import json
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.eval.evalset import EvalItem

MAX_ATTEMPTS = 2  # JSON이 깨지면 한 번 더 묻는다
CORRECT, WRONG = "맞음", "틀림"

SYSTEM = (
    "당신은 사내 규정 챗봇의 답을 채점하는 채점자입니다. "
    "주어진 글만 보고 판단하고, 요청한 JSON만 씁니다."
)

RUBRIC = (
    "정답성: 기대 답의 결론·숫자·조건을 모두 담으면 맞음, 하나라도 "
    "빠지거나 다르면 틀림(부분 정답은 틀림)",
    "개정 충돌 문항은 개정 뒤 규정이 기준이다. 옛 규정을 지금 "
    "규정처럼 말하면 틀림",
    "답의 길이·말투·자신감은 점수에 넣지 않는다",
)

CORRECT_TEMPLATE = """\
[질문]
{question}

[기대 답]
{expected}

[챗봇 답]
{answer}
{note}
[채점 기준]
{rubric}

reason에 판단 근거를 한두 문장으로 먼저 쓰고, verdict에 "맞음" 또는
"틀림"을 씁니다. 형식: {{"reason": "…", "verdict": "맞음"}}"""

REVISED_NOTE = "\n[문항 종류] 개정 충돌: 규정이 바뀐 문항입니다.\n"


@dataclass(frozen=True)
class Verdict:
    label: str  # "맞음"·"틀림", 채점이 실패하면 ""
    reason: str


def numbered(lines: list[str]) -> str:
    return "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1))


class Judge:
    """채점 모델을 감싼다. 같은 요청은 캐시에서 꺼낸다."""

    def __init__(self, llm: CachedLLM):
        self.llm = llm
        self.failures = 0  # 두 번 물어도 JSON을 못 읽은 수

    def correctness(self, item: EvalItem, answer: str) -> Verdict:
        note = REVISED_NOTE if item.tags["type"] == "개정 충돌" else ""
        prompt = CORRECT_TEMPLATE.format(
            question=item.question, expected=item.answer, answer=answer,
            note=note, rubric=numbered(list(RUBRIC)))
        data = self.ask(prompt, lambda d: d["verdict"] in (CORRECT, WRONG))
        if data is None:
            return Verdict("", "채점 실패")
        return Verdict(data["verdict"], str(data.get("reason", "")))

    def ask(self, prompt: str, valid) -> dict | None:
        """JSON을 받아 valid(data)로 모양을 확인한다. 깨지면 1회 더."""
        for attempt in range(MAX_ATTEMPTS):
            raw = self.llm.generate(prompt, system=SYSTEM,
                                    attempt=attempt).text
            try:
                data = json.loads(raw)
                if isinstance(data, dict) and valid(data):
                    return data
            except (ValueError, KeyError, TypeError):
                pass
        self.failures += 1
        return None
