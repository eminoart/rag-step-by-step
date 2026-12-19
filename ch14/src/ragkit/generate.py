"""근거 달고 답하기(5장): 번호 붙인 청크 → 답 → 인용 검증 → 거절.

프롬프트 안 넷(PROMPTS):
  instruct    ① 지시만: 문장 끝에 [번호], 답이 없으면 거절 문장
  example     ② ①에 예시 하나
  json        ③ 구조화 출력(JSON 스키마): sentences·refused
  json-first  ④ ③에 '결론 먼저' 규칙
거절은 두 가지다. 점수 거절: 검색 1위 점수가 임계값보다 낮으면 LLM을
부르지 않는다. LLM 거절: LLM이 거절한다(①② 거절 문장, ③④ refused = true).
검사 넷: 인용 없는 문장, 없는 번호, 깨진 JSON, 인용한 청크와 거의 안
겹치는 문장(깨진 글). 걸리면 한 번 다시 받고, 또 걸리면 거절로 돌린다.
"""

import json
import re
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.facts import squash
from ragkit.pipeline import SYSTEM, Hit

REFUSAL = "제공된 문서에서 답을 찾지 못했습니다."
PROMPTS = ("instruct", "example", "json", "json-first")
JSON_PROMPTS = ("json", "json-first")
MAX_ATTEMPTS = 2  # 첫 시도 + 재시도 1회
MIN_OVERLAP = 0.2  # 인용 청크와 겹치는 두 글자 묶음이 이보다 적으면 실패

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
    citations: tuple[int, ...]  # 청크 번호(1부터)


@dataclass(frozen=True)
class Answer:
    sentences: tuple[Sentence, ...]
    refused: bool
    stage: str | None = None  # 거절한 단계: "score"·"llm"·"check"
    problems: tuple[str, ...] = ()  # 재시도 뒤에도 남은 검사 문제
    retries: int = 0
    raw: str = ""  # 모델이 준 글 그대로(점수 거절이면 빈 글)
    first: str = ""  # 다시 받았으면 첫 시도에 받은 글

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


def gen_config(variant: str, provider: str = "gemini") -> dict:
    """③④는 JSON 스키마를 생성 설정으로 보낸다(캐시 키에도 들어감).
    13장: 같은 스키마를 공급자마다 그 API의 이름으로 싣는다."""
    if variant not in JSON_PROMPTS:
        return {}
    if provider == "openai":  # 6장 GPT 설정 + 스키마(strict)
        return {"reasoning": {"effort": "low"}, "store": False,
                "text": {"format": {"type": "json_schema",
                                    "name": "answer", "strict": True,
                                    "schema": strict(ANSWER_SCHEMA)}}}
    if provider == "ollama":  # 생각 끔, 문맥 8K(기본 4K면 잘림)
        return {"format": ANSWER_SCHEMA, "think": False,
                "options": {"num_ctx": 8192}}
    return {"response_mime_type": "application/json",
            "response_json_schema": ANSWER_SCHEMA}


def strict(schema: dict) -> dict:
    """OpenAI strict 모드: 객체마다 additionalProperties false."""
    out = dict(schema)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out["properties"] = {k: strict(v)
                             for k, v in out["properties"].items()}
    if out.get("type") == "array":
        out["items"] = strict(out["items"])
    return out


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


def pairs(text: str) -> set[str]:
    """띄어쓰기·쉼표를 지운 글의 두 글자 묶음."""
    flat = squash(text)
    return {flat[i:i + 2] for i in range(len(flat) - 1)}


def overlap(sentence: str, chunks: list[str]) -> float:
    """문장의 두 글자 묶음 중 인용 청크에도 있는 비율."""
    mine = pairs(sentence)
    theirs = set().union(*(pairs(c) for c in chunks))
    return len(mine & theirs) / len(mine) if mine else 0.0


def overlap_problems(
    sentences: list[Sentence], hits: list[Hit]
) -> list[str]:
    """네 번째 검사: 번호가 가리키는 청크와 글자가 거의 안 겹치는 문장.

    내용이 맞는지는 6장(충실도)이 잰다. 여기서는 깨진 글만 거른다.
    """
    problems = []
    for n, s in enumerate(sentences, 1):
        cited = [hits[c - 1].chunk.text for c in s.citations]
        share = overlap(s.text, cited)
        if share < MIN_OVERLAP:
            problems.append(f"{n}번 문장 인용 청크와 겹침 {share:.0%}")
    return problems


def read_reply(
    variant: str, raw: str, hits: list[Hit]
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
    problems = citation_problems(sentences, refused, len(hits))
    if not problems and not refused:  # 번호가 맞아야 청크를 찾는다
        problems = overlap_problems(sentences, hits)
    return sentences, refused, problems


def answer_with_citations(
    llm: CachedLLM, variant: str, question: str, hits: list[Hit],
    titles: dict[str, str], threshold: float | None = None,
) -> Answer:
    """점수 거절 임계값 → 생성 → 검사 넷(하나라도 걸리면 1회 재시도)."""
    provider = getattr(llm, "provider", "gemini")
    if llm.gen_config != gen_config(variant, provider):
        raise ValueError(f"{variant} 안에 맞는 gen_config가 아닙니다")
    if threshold is not None and hits[0].score < threshold:
        return Answer((), True, stage="score")
    prompt = build_prompt(variant, question, hits, titles)
    first = ""
    for attempt in range(MAX_ATTEMPTS):
        raw = llm.generate(prompt, system=SYSTEM, attempt=attempt).text
        sentences, refused, problems = read_reply(variant, raw, hits)
        if not problems:
            break
        first = first or raw
    if problems:  # 다시 받아도 걸리면 보여 주지 않고 거절로 돌린다
        return Answer((), True, "check", tuple(problems), attempt, raw, first)
    stage = "llm" if refused else None
    return Answer(tuple(sentences), refused, stage, (), attempt, raw, first)
