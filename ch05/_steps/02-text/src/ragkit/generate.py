"""근거 달고 답하기(5장, 2단계 시점): 번호 붙인 청크와 인용 검사.

프롬프트 안 둘(PROMPTS):
  instruct    ① 지시만: 문장 끝에 [번호], 답이 없으면 거절 문장
  example     ② ①에 예시 하나
받은 글을 문장으로 나눠 인용 번호를 검사한다(인용 없는 문장, 없는 번호).
"""

import re
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.pipeline import SYSTEM, Hit

REFUSAL = "제공된 문서에서 답을 찾지 못했습니다."
PROMPTS = ("instruct", "example")

TEXT_RULES = f"""\
[규칙]
1. 위 조각만 근거로 답합니다. 조각에 없는 내용은 쓰지 않습니다.
2. 문장마다 끝에 근거 조각 번호를 [1]처럼 붙입니다. 둘이면 [1][3].
3. 조각에서 답을 찾을 수 없으면 다른 말 없이 아래 한 문장만 씁니다.
   {REFUSAL}"""

# 예시는 실제 문서에 없는 주제로 만든다(답을 흘리지 않게)
EXAMPLE = """\
[예시]
조각: [1] doc-00 사물함 이용 안내
사물함 열쇠를 잃어버리면 총무팀에서 새 열쇠를 받는다.
질문: 사물함 열쇠 잃어버렸어요
답: 총무팀에 가서 새 열쇠를 받으면 됩니다 [1]."""


@dataclass(frozen=True)
class Sentence:
    text: str
    citations: tuple[int, ...]  # 청크 번호(1부터)


@dataclass(frozen=True)
class Answer:
    sentences: tuple[Sentence, ...]
    refused: bool
    problems: tuple[str, ...] = ()  # 형식 문제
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
    """순서를 지키며 겹친 번호를 뺀다."""
    return tuple(dict.fromkeys(numbers))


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


# ---- 받은 글 읽기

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


def answer_with_citations(
    llm: CachedLLM, variant: str, question: str, hits: list[Hit],
    titles: dict[str, str],
) -> Answer:
    """생성 → 글 읽기 → 형식 검사."""
    prompt = build_prompt(variant, question, hits, titles)
    raw = llm.generate(prompt, system=SYSTEM).text
    sentences, refused = parse_text(raw)
    problems = citation_problems(sentences, refused, len(hits))
    return Answer(tuple(sentences), refused, tuple(problems), raw=raw)
