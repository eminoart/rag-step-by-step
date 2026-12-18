"""근거 달고 답하기(5장, 4단계 시점): ③④ 구조화 출력과 재시도.

프롬프트 안 넷(PROMPTS):
  instruct    ① 지시만: 문장 끝에 [번호], 답이 없으면 거절 문장
  example     ② ①에 예시 하나
  json        ③ 구조화 출력(JSON 스키마): sentences·refused
  json-first  ④ ③에 '결론 먼저' 규칙
거절은 LLM이 한다(①② 거절 문장, ③④ refused = true).
형식이 어긋나면(인용 없는 문장, 없는 번호, 깨진 JSON) 한 번 다시 받는다.
"""

import json
import re
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.pipeline import SYSTEM, Hit

REFUSAL = "제공된 문서에서 답을 찾지 못했습니다."
PROMPTS = ("instruct", "example", "json", "json-first")
JSON_PROMPTS = ("json", "json-first")
MAX_ATTEMPTS = 2  # 첫 시도 + 재시도 1회

TEXT_RULES = f"""\
[규칙]
1. 위 조각만 근거로 답합니다. 조각에 없는 내용은 쓰지 않습니다.
2. 문장마다 끝에 근거 조각 번호를 [1]처럼 붙입니다. 둘이면 [1][3].
3. 조각에서 답을 찾을 수 없으면 다른 말 없이 아래 한 문장만 씁니다.
   {REFUSAL}"""

JSON_RULES = """\
[규칙]
1. 위 조각만 근거로 답합니다. 조각에 없는 내용은 쓰지 않습니다.
2. 답을 문장으로 나눠 sentences에 넣고, 문장마다 citations에
   근거 조각 번호를 넣습니다.
3. 조각에서 답을 찾을 수 없으면 refused를 true로, sentences를 빈
   목록으로 둡니다."""

FIRST_RULE = """\
4. 첫 문장에는 질문에 대한 결론(된다·안 된다, 예·아니요, 숫자)을
   씁니다. 조건과 예외는 그다음 문장에 씁니다."""

# 예시는 실제 문서에 없는 주제로 만든다(답을 흘리지 않게)
EXAMPLE = """\
[예시]
조각: [1] doc-00 사물함 이용 안내
사물함 열쇠를 잃어버리면 총무팀에서 새 열쇠를 받는다.
질문: 사물함 열쇠 잃어버렸어요
답: 총무팀에 가서 새 열쇠를 받으면 됩니다 [1]."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "근거 조각 번호",
                    },
                },
                "required": ["text", "citations"],
            },
        },
        "refused": {
            "type": "boolean",
            "description": "조각에서 답을 찾을 수 없으면 true",
        },
    },
    "required": ["sentences", "refused"],
}


@dataclass(frozen=True)
class Sentence:
    text: str
    citations: tuple[int, ...]  # 조각 번호(1부터)


@dataclass(frozen=True)
class Answer:
    sentences: tuple[Sentence, ...]
    refused: bool
    problems: tuple[str, ...] = ()  # 재시도 뒤에도 남은 형식 문제
    retries: int = 0
    raw: str = ""  # 모델이 준 글 그대로

    def text(self) -> str:
        """사용자에게 보여 줄 답. 인용은 문장 끝에 [번호]로."""
        if self.refused:
            return REFUSAL
        return " ".join(f"{s.text} {marks(s.citations)}".strip()
                        for s in self.sentences)

    def citations(self) -> list[int]:
        return sorted({n for s in self.sentences for n in s.citations})


def marks(citations) -> str:
    return "".join(f"[{n}]" for n in citations)


def unique(numbers) -> tuple[int, ...]:
    """순서를 지키며 겹친 번호를 뺀다(스키마로는 막을 수 없음)."""
    return tuple(dict.fromkeys(numbers))


def gen_config(variant: str) -> dict:
    """③④는 JSON 스키마를 생성 설정으로 보낸다(캐시 키에도 들어감)."""
    if variant not in JSON_PROMPTS:
        return {}
    return {"response_mime_type": "application/json",
            "response_json_schema": ANSWER_SCHEMA}


def number_chunks(hits: list[Hit], titles: dict[str, str]) -> str:
    """검색 순위대로 [1]~[k] 번호, 문서 id·제목, 청크 글."""
    blocks = []
    for n, hit in enumerate(hits, 1):
        doc = hit.chunk.doc_id
        blocks.append(f"[{n}] {doc} {titles[doc]}\n{hit.chunk.text}")
    return "\n\n".join(blocks)


def rules(variant: str) -> str:
    if variant not in PROMPTS:
        raise ValueError(f"프롬프트 안은 {', '.join(PROMPTS)} 중 하나")
    if variant == "json-first":
        return JSON_RULES + "\n" + FIRST_RULE
    if variant in JSON_PROMPTS:
        return JSON_RULES
    if variant == "example":
        return TEXT_RULES + "\n\n" + EXAMPLE
    return TEXT_RULES


def build_prompt(
    variant: str, question: str, hits: list[Hit], titles: dict[str, str]
) -> str:
    return (
        "아래는 사내 문서에서 찾은 조각입니다.\n\n"
        f"{number_chunks(hits, titles)}\n\n{rules(variant)}\n\n"
        f"[질문]\n{question}"
    )


# ---- 받은 글 읽기: ①②는 글, ③④는 JSON

CITATION = re.compile(r"\[(\d+)\]")
BULLET = re.compile(r"^(?:[-*•]|\d+\.)\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def parse_text(raw: str) -> tuple[list[Sentence], bool]:
    """글을 문장으로 나누고 문장마다 [번호]를 떼어 낸다."""
    pieces = []
    for line in raw.replace("**", "").splitlines():
        line = BULLET.sub("", line.strip())
        pieces += [p for p in SENTENCE_END.split(line) if p.strip()]
    sentences = []
    for piece in pieces:
        numbers = unique(int(n) for n in CITATION.findall(piece))
        text = " ".join(CITATION.sub("", piece).split())
        text = re.sub(r"\s+([.!?])", r"\1", text)  # "다 ." → "다."
        if text.strip(".") or not sentences:
            sentences.append(Sentence(text, numbers))
        else:  # "… 합니다. [2]"처럼 번호만 떨어진 조각은 앞 문장에
            last = sentences.pop()
            numbers = unique(last.citations + numbers)
            sentences.append(Sentence(last.text, numbers))
    refused = any(s.text == REFUSAL for s in sentences)
    return sentences, refused


def parse_json(raw: str) -> tuple[list[Sentence], bool]:
    """스키마 모양이 아니면 ValueError(json.JSONDecodeError 포함)."""
    data = json.loads(raw)
    items = data.get("sentences") if isinstance(data, dict) else None
    if not isinstance(items, list) or not isinstance(
            data.get("refused"), bool):
        raise ValueError("sentences·refused가 없음")
    sentences = []
    for item in items:
        numbers = item.get("citations") if isinstance(item, dict) else None
        if not isinstance(numbers, list) or not all(
                isinstance(n, int) for n in numbers):
            raise ValueError("citations가 정수 목록이 아님")
        sentences.append(Sentence(str(item.get("text", "")).strip(),
                                  unique(numbers)))
    return sentences, data["refused"]


def citation_problems(
    sentences: list[Sentence], refused: bool, k: int
) -> list[str]:
    """인용 형식 검사. 문제가 없으면 빈 목록."""
    if refused:
        others = [s for s in sentences if s.text != REFUSAL]
        return ["거절 문장과 답이 섞임"] if others else []
    if not sentences:
        return ["빈 답"]
    problems = []
    for n, s in enumerate(sentences, 1):
        if not s.citations:
            problems.append(f"{n}번 문장 인용 없음")
        wrong = [c for c in s.citations if not 1 <= c <= k]
        if wrong:
            problems.append(f"{n}번 문장 없는 번호 {marks(wrong)}")
    return problems


def read_reply(
    variant: str, raw: str, k: int
) -> tuple[list[Sentence], bool, list[str]]:
    """(문장, 거절 여부, 형식 문제)."""
    if variant not in JSON_PROMPTS:
        sentences, refused = parse_text(raw)
    else:
        try:
            sentences, refused = parse_json(raw)
        except ValueError:
            return [], False, ["JSON 깨짐"]
        if refused:  # refused면 문장은 보지 않는다(거절 문장은 코드가)
            sentences = []
    return sentences, refused, citation_problems(sentences, refused, k)


def answer_with_citations(
    llm: CachedLLM, variant: str, question: str, hits: list[Hit],
    titles: dict[str, str],
) -> Answer:
    """생성 → 형식 검사(실패하면 1회 재시도)."""
    if llm.gen_config != gen_config(variant):
        raise ValueError(f"{variant} 안에 맞는 gen_config가 아닙니다")
    prompt = build_prompt(variant, question, hits, titles)
    for attempt in range(MAX_ATTEMPTS):
        raw = llm.generate(prompt, system=SYSTEM, attempt=attempt).text
        sentences, refused, problems = read_reply(variant, raw, len(hits))
        if not problems:
            break
    return Answer(tuple(sentences), refused, tuple(problems),
                  retries=attempt, raw=raw)
