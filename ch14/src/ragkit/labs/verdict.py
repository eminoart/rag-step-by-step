"""답 판정 초안: 사실표로 자동으로 매기고, 애매하면 사람 확인 표시(2장).

판정 넷: 맞음 · 틀림 · 지어냄 · 모른다고 함
- 맞음: 정답 사실의 표현이 답에 있다.
- 틀림: 정답이 없고, 문서에 있는 다른 값(옛 규정 등)을 댔다.
- 지어냄: 근거 없이 만든 내용을 단정했다(문서 없이 답했거나,
  어느 문서에도 없는 숫자를 댔거나, 답 없는 질문에 답했다).
- 모른다고 함: 답을 피했다. 답 없는 질문이면 이것이 정답이다.
원인(v0에서 틀렸을 때): 정답 사실이 찾은 청크 안에 있었으면 '답변',
없었으면 '검색'. 답 없는 질문에 답했으면(FP1) '답변'. 이 두 갈래는
이 책의 묶음이다(Barnett 외 2024의 실패 지점 7개를 크게 둘로 나눈 것).
사실표는 값이 있는지만 본다. 예/아니요 질문은 기대 결론(expect)과
답 첫 문장의 결론을 견주어, 반대이거나 결론이 없으면 '맞음?'로 둔다.
"""

from dataclasses import dataclass

from ragkit.facts import FactTable, fact_found, numbers_with_unit, squash
from ragkit.pipeline import Doc, Hit

REFUSALS = [
    "알 수 없", "모르", "확인할 수 없", "확인되지 않", "찾을 수 없",
    "나와 있지 않", "명시되어 있지 않", "언급되어 있지 않",
    "포함되어 있지 않", "정보가 없", "내용이 없", "답변드리기 어렵",
]
# 예/아니요 결론 신호(답 첫 문장에서 찾는다). 첫 낱말을 먼저 보고,
# 없으면 문장 속 신호를 아니요 쪽부터 본다
NO_START = ("아니요", "아니오")
YES_START = ("네", "예,")
NO_SIGNALS = [
    "안 됩니다", "안 돼요", "안 되", "불가", "않습니다", "않아요",
    "없습니다", "어렵습니다",
]
YES_SIGNALS = ["가능", "할 수 있", "됩니다", "돼요", "괜찮"]
YES_NO = {"yes": "예", "no": "아니요"}


@dataclass(frozen=True)
class Verdict:
    label: str
    correct: bool
    cause: str = "-"  # 검색 / 답변 / -
    evidence: str = "-"  # 청크 안 / 문서만 / 못 찾음 / -
    review: bool = False  # 규칙이 애매해 사람이 꼭 볼 것
    note: str = ""


def refused(text: str) -> bool:
    flat = squash(text)
    return any(squash(phrase) in flat for phrase in REFUSALS)


def first_sentence(text: str) -> str:
    """답의 첫 문장(결론이 오는 자리)."""
    flat = text.strip().replace("**", "")
    for mark in [". ", ".\n", "!", "?", "\n"]:
        flat = flat.split(mark)[0]
    return flat


def conclusion(text: str) -> str | None:
    """답 첫 문장의 결론: "yes", "no", 못 찾으면 None."""
    head = first_sentence(text)
    if head.startswith(NO_START):
        return "no"
    if head.startswith(YES_START):
        return "yes"
    if any(word in head for word in NO_SIGNALS):
        return "no"
    if any(word in head for word in YES_SIGNALS):
        return "yes"
    return None


def label_answer(
    question: dict, text: str, table: FactTable,
    corpus_numbers: set[str], with_docs: bool,
) -> tuple[str, bool, str]:
    """(판정, 사람 확인 필요, 메모)."""
    if not question["answerable"]:
        if refused(text):
            return "모른다고 함", False, ""
        return "지어냄", False, "답 없는 질문에 답함"
    facts = [table.fact(k) for k in question["facts"]]
    old = [table.fact(k) for k in question["outdated"]]
    has_answer = all(fact_found(text, f) for f in facts)
    has_old = any(fact_found(text, f) for f in old)
    if has_answer:
        review, note = check_correct(question, text, has_old)
        return "맞음", review, note
    if has_old:
        return "틀림", False, "옛 규정 값"
    if refused(text):
        return "모른다고 함", False, ""
    if not with_docs:
        return "지어냄", True, "문서 없이 단정"
    invented = numbers_with_unit(text) - corpus_numbers
    if invented:
        return "지어냄", True, "문서에 없는 숫자 " + ", ".join(
            sorted(invented))
    return "틀림", True, "정답 사실 없음"


def check_correct(
    question: dict, text: str, has_old: bool
) -> tuple[bool, str]:
    """'맞음'이지만 사람이 읽어야 할 까닭: (사람 확인 필요, 메모)."""
    notes = []
    if has_old or refused(text):
        notes.append("옛 값·거절도 섞임")
    expect = question.get("expect")  # 예/아니요 질문에만 있다
    said = conclusion(text)
    if expect and said != expect:
        why = "결론 없음" if said is None else "결론 반대"
        notes.append(f"{why}(기대: {YES_NO[expect]})")
    return bool(notes), ", ".join(notes)


def evidence_in_hits(
    question: dict, hits: list[Hit], table: FactTable
) -> str:
    """정답 사실이 찾은 청크 안에 있었나."""
    found_docs = {hit.chunk.doc_id for hit in hits}
    if not found_docs & set(question["docs"]):
        return "못 찾음"
    for key in question["facts"]:
        fact = table.fact(key)
        inside = any(
            hit.chunk.doc_id in question["docs"]
            and fact_found(hit.chunk.text, fact)
            for hit in hits
        )
        if not inside:
            return "문서만"  # 정답 문서는 찾았지만 그 부분이 아님
    return "청크 안"


def judge(
    question: dict, text: str, table: FactTable, docs: dict[str, Doc],
    hits: list[Hit] | None = None,
) -> Verdict:
    """hits가 없으면 '문서 없이' 답한 것으로 본다."""
    corpus = set()
    for doc in docs.values():
        corpus |= numbers_with_unit(doc.text)
    label, review, note = label_answer(
        question, text, table, corpus, with_docs=hits is not None
    )
    answerable = question["answerable"]
    correct = (label == "맞음") if answerable else (label == "모른다고 함")
    if hits is None or not answerable:
        cause = "답변" if hits is not None and not correct else "-"
        return Verdict(label, correct, cause, "-", review, note)
    evidence = evidence_in_hits(question, hits, table)
    cause = "-"
    if not correct:
        cause = "답변" if evidence == "청크 안" else "검색"
    return Verdict(label, correct, cause, evidence, review, note)
