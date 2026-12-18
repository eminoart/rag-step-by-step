"""사람 표본 10건을 세 번째 모델이 매긴다(7장, 결정 day6-11).

uv run python -m ragkit.labs.fintech_astra_labels

결정 day6-7의 '저자 A가 실제 답 10건'을 작가가 바꿨다(day6-11). 시트
A와 같은 10건·같은 글(질문·기대 답·답·인용 청크)·같은 4줄 기준을
OpenAI gpt-6.2-astra에게 주고 정답성·충실도·이유를 받는다. 사람
라벨이 아니라 세 번째 모델의 라벨이다. 시트 A는 빈 채로 두고 결과는
따로 쓴다. 일치도는 labs.fintech_agreement의 ④가 본다.
캐시: cache/ch07-astra.jsonl(처음 한 번만 API, 그 뒤 키 없이 재생)
"""

import csv
import json
import sys
from pathlib import Path

from ragkit.cache import CachedLLM
from ragkit.config import ASTRA_MODEL, CACHE_DIR
from ragkit.eval.answer_metrics import NOT_APPLICABLE
from ragkit.eval.judge import CORRECT, RUBRIC, WRONG, GptLLM
from ragkit.eval.labels import (
    CORRECT_LABELS, FAITH_CHOICES, write_csv, write_markdown,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs, open_fintech, print_cost
from ragkit.labs.fintech_label_sheet import SHEET, notes

ASTRA_CACHE = "ch07-astra"
ASTRA_SHEET = SHEET.with_name("fintech-v1-judge-labels-astra.csv")
MAX_ATTEMPTS = 2  # 값이 정해진 라벨이 아니면 한 번 더 묻는다

SYSTEM = (
    "당신은 핀테크 약관 챗봇의 답을 매기는 라벨 검토자입니다. "
    "시트에 있는 글만 보고 판단합니다."
)

# 사람 시트 머리와 같은 라벨 값 안내(labels.HOW_TO)
CHOICES = (
    f"정답성: {CORRECT}·{WRONG} 중 하나",
    f"충실도: {'·'.join(FAITH_CHOICES)} 중 하나. 거절한 답은 "
    f"'{NOT_APPLICABLE}'(주장이 없음)",
    "이유: 한 줄. 틀림·일부·아님이면 무엇이 빠졌거나 다른지 적는다",
)

TEMPLATE = """\
[채점 기준]
{rubric}

[라벨 값]
{choices}

[질문]
{question}

[기대 답]
{expected}

[답]
{answer}

[인용 청크]
{chunks}

reason에 이유 한 줄을 먼저 쓰고, correct에 정답성, faith에 충실도를
씁니다."""

# 구조화 출력: 라벨 값을 enum으로 묶는다(정해진 값만 나온다)
SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "correct": {"type": "string", "enum": list(CORRECT_LABELS)},
        "faith": {"type": "string", "enum": list(FAITH_CHOICES)},
    },
    "required": ["reason", "correct", "faith"],
    "additionalProperties": False,
}


def astra_llm(log) -> CachedLLM:
    """6장 GPT 채점자와 같은 Responses API 설정, 형식만 json_schema."""
    llm = GptLLM(ASTRA_MODEL, gen_config={
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_schema", "name": "label",
                            "schema": SCHEMA, "strict": True}},
        "store": False,  # 응답 객체를 보관하지 않음
    })
    return CachedLLM(llm, CACHE_DIR / f"{ASTRA_CACHE}.jsonl", log)


def numbered(lines) -> str:
    return "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1))


def prompt(row: dict) -> str:
    return TEMPLATE.format(
        rubric=numbered(RUBRIC), choices="\n".join(f"- {c}"
                                                   for c in CHOICES),
        question=row["질문"], expected=row["기대 답"], answer=row["답"],
        chunks=row["인용 청크"])


def parse(text: str) -> dict | None:
    """모델 답(JSON) → 라벨 세 칸. 정해진 값이 아니면 None."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    if data.get("correct") not in CORRECT_LABELS:
        return None
    if data.get("faith") not in FAITH_CHOICES:
        return None
    reason = " ".join(str(data.get("reason", "")).split())  # 한 줄로
    return {"정답성": data["correct"], "충실도": data["faith"],
            "이유": reason}


def label(llm, row: dict) -> dict:
    for attempt in range(MAX_ATTEMPTS):
        found = parse(llm.generate(prompt(row), system=SYSTEM,
                                   attempt=attempt).text)
        if found:
            return row | found
    sys.exit(f"{row['id']}: {ASTRA_MODEL}가 정해진 라벨 값을 "
             "주지 않았습니다")


def read_sheet(path: Path) -> list[dict]:
    """시트 A의 줄(라벨 칸은 비어 있다)."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    if not SHEET.exists():
        sys.exit(f"시트 A가 없습니다: {SHEET}\n  "
                 "labs.fintech_label_sheet를 먼저 실행하세요.")
    _, meta = open_fintech()  # 문서가 바뀌었으면 여기서 멈춘다
    log = costs()
    llm = astra_llm(log)
    rows = read_sheet(SHEET)
    print(f"[표본] 시트 A의 {len(rows)}건 그대로(결정 day6-7 표본), "
          f"매긴 모델 {ASTRA_MODEL}")
    print("  사람 라벨이 아니라 세 번째 모델(OpenAI)의 라벨입니다")
    with friendly_errors():
        labeled = [label(llm, row) for row in rows]
    for row in labeled:
        print(f"  {row['번호']:>2} {row['id']} {row['정답성']} · "
              f"{row['충실도']} — {row['이유']}")
    tally(labeled)
    write_csv(ASTRA_SHEET, labeled)
    md = ASTRA_SHEET.with_suffix(".md")
    title = (f"fintech-v1 채점 라벨 시트: {ASTRA_MODEL}"
             "(세 번째 모델, 사람 아님)")
    # notes의 첫 줄(사람에게 빈칸 안내)은 빼고 판정 출처를 단다
    write_markdown(md, labeled, title, notes(meta)[1:] + [
        f"- 결정 day6-11: 저자 A 대신 {ASTRA_MODEL}가 시트 A와 같은 "
        "글·기준으로 매겼습니다. 사람 확인이 아닙니다."])
    print(f"[시트] {ASTRA_SHEET}, 읽기용 {md}")
    print(f"[시트 A] {SHEET}는 빈 채로 둠")
    print_cost(log)


def tally(rows: list[dict]) -> None:
    for key, choices in (("정답성", CORRECT_LABELS),
                         ("충실도", FAITH_CHOICES)):
        counts = [f"{c} {sum(r[key] == c for r in rows)}"
                  for c in choices]
        print(f"[집계] {key}: {', '.join(counts)}")


if __name__ == "__main__":
    main()
