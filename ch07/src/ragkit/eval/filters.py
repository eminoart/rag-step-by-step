"""규칙 필터(4장 절차 ④): 사람이 보기 전에 기계로 거를 수 있는 것.

① 인용이 원문에 없음(synth.parse에서 이미 표시)
② 너무 쉬움: 질문 글자 2-gram의 대부분이 근거 문장에 그대로 있다
③ 중복: 앞선 질문(2장 10문항 포함)과 임베딩 코사인 0.92 이상
④ 숫자 불일치: 기대 답의 숫자가 근거 인용·사실표 어디에도 없다(표가 비면 인용만)
임계값은 이 데이터에서 고른 값이다(출력에 함께 찍는다).
"""

import re

from ragkit.eval.synth import Candidate
from ragkit.facts import FactTable, numbers_with_unit
from ragkit.llm import LLM
from ragkit.pipeline import embed_texts
from ragkit.search import normalize

EASY_OVERLAP = 0.6  # ② 질문 2-gram 중 근거에 있는 비율이 이 이상이면
DUPLICATE_COS = 0.92  # ③ 이 이상이면 같은 질문으로 본다


def bigrams(text: str) -> set[str]:
    """띄어쓰기·문장부호를 지운 글자 2-gram("연차신청" → 연차·차신·신청)."""
    flat = re.sub(r"[\W_]", "", text)
    return {flat[i:i + 2] for i in range(len(flat) - 1)}


def lexical_overlap(question: str, quotes: list[str]) -> float:
    """질문의 2-gram 가운데 근거 문장에도 있는 것의 비율."""
    mine = bigrams(question)
    if not mine:
        return 0.0
    theirs = set().union(*(bigrams(q) for q in quotes))
    return len(mine & theirs) / len(mine)


def stray_numbers(cand: Candidate, table: FactTable) -> set[str]:
    """기대 답에만 있고 근거 인용·그 문서 사실표에는 없는 숫자."""
    doc_ids = {e.doc_id for e in cand.evidence}
    known = set()
    for e in cand.evidence:
        known |= numbers_with_unit(e.quote)
    for doc in table.docs:
        if doc.id in doc_ids:
            for fact in doc.facts:
                known |= numbers_with_unit(fact.text)
            for value in doc.meta.values():  # 시행일 등 날짜
                known |= date_words(value)
    return numbers_with_unit(cand.answer) - known


def date_words(value: str) -> set[str]:
    """'2026-11-01' → 2026-, 11-, 01과 2026년, 11월, 1일(답에 쓰는 꼴)."""
    found = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
    if not found:
        return numbers_with_unit(value)
    year, month, day = found.groups()
    return numbers_with_unit(value) | {
        f"{year}년", f"{int(month)}월", f"{int(day)}일"}


def numbers_ok(cand: Candidate, table: FactTable) -> bool:
    return not stray_numbers(cand, table)


def difficulty(cand: Candidate) -> str:
    """질문이 근거와 글자를 얼마나 나눠 쓰나로 매긴 대략의 난이도."""
    if not cand.evidence:
        return "-"
    score = lexical_overlap(cand.question, [e.quote for e in cand.evidence])
    if score >= 0.4:
        return "쉬움"
    return "보통" if score >= 0.2 else "어려움"


def rule_filters(cands: list[Candidate], table: FactTable) -> None:
    """②·④를 적용해 cand.problem에 이유를 적는다(①은 이미 적힘)."""
    for cand in cands:
        if cand.problem or not cand.evidence:
            continue
        quotes = [e.quote for e in cand.evidence]
        score = lexical_overlap(cand.question, quotes)
        if score >= EASY_OVERLAP:
            cand.problem, cand.detail = "② 너무 쉬움", f"겹침 {score:.2f}"
        elif not numbers_ok(cand, table):
            cand.problem = "④ 숫자 불일치"
            cand.detail = "답에만 있는 숫자 " + ", ".join(
                sorted(stray_numbers(cand, table)))


def duplicate_filter(
    llm: LLM, cands: list[Candidate], seed_questions: list[str]
) -> None:
    """③ 남은 후보를 앞에서부터 보며, 이미 남긴 질문과 너무 가까우면 뺀다."""
    alive = [c for c in cands if not c.problem]
    if not alive:
        return
    texts = seed_questions + [c.question for c in alive]
    vectors = normalize(embed_texts(llm, texts, "query"))
    kept = list(range(len(seed_questions)))  # 2장 질문은 늘 남긴다
    for n, cand in enumerate(alive, len(seed_questions)):
        if not kept:  # 견줄 질문이 없다(2장 문항 없이 만들 때 첫 질문)
            kept.append(n)
            continue
        sims = vectors[kept] @ vectors[n]
        best = int(sims.argmax())
        if sims[best] >= DUPLICATE_COS:
            cand.problem = "③ 중복"
            cand.detail = f"“{texts[kept[best]]}”와 코사인 {sims[best]:.2f}"
        else:
            kept.append(n)


def tally(cands: list[Candidate]) -> dict[str, int]:
    """탈락 이유별 수."""
    reasons: dict[str, int] = {}
    for cand in cands:
        if cand.problem:
            reasons[cand.problem] = reasons.get(cand.problem, 0) + 1
    return dict(sorted(reasons.items()))
