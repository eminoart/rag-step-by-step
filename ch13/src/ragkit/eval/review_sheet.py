"""사람 검토(4장 절차 ⑤): 후보 고르기 → 검토 시트 → 검토 결과 반영.

시트는 CSV(기계가 읽음)와 Markdown(사람이 읽음) 두 가지로 쓴다.
판정은 셋 중 하나: 유지 · 고침 · 버림. 고침이면 '고친 …' 칸을 채운다.
"""

import csv
import math
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path

from ragkit.eval.evalset import EvalItem, Evidence, make_evidence
from ragkit.eval.filters import difficulty
from ragkit.eval.synth import REAL_SHARE, Candidate
from ragkit.facts import FactTable, contains
from ragkit.pipeline import Doc

# 새로 고를 문항 수(2장 10문항과 합쳐 사실 18·절차 12·비교 10·개정 충돌 10
# ·답 없음 10 = 60)
NEW_QUOTA = {"사실": 14, "절차": 10, "비교": 10, "개정 충돌": 7, "답 없음": 9}
DOC_CAP = 3  # 한 문서를 첫 근거로 삼는 문항은 3개까지
# 고르는 순서: 쓸 수 있는 문서가 적은 유형부터(개정 공지는 4개뿐)
ORDER = ["개정 충돌", "비교", "절차", "사실", "답 없음"]
RESERVE = 3  # 유형마다 예비 후보 수(본 문항을 버리면 채운다)
VERDICTS = ("유지", "고침", "버림")
CRITERIA = [
    "근거만으로 답할 수 있나(인용 밖 지식이 필요하면 고침·버림)",
    "답이 하나로 정해지나(사람마다 다르게 답할 수 있으면 고침)",
    "직원이 실제로 물을 법한가(어색한 말투·없을 상황이면 고침·버림)",
    "너무 쉽지 않나(질문이 근거 문장을 거의 베꼈으면 고침)",
    "답 없음 문항은 정말 어느 문서에도 답이 없나(있으면 버림)",
]
HOW_TO = [
    "- 본 문항마다 판정에 유지·고침·버림 중 하나를 고릅니다(빈칸이면 "
    "동결하지 않습니다).",
    "- 고침이면 메모에 고친 질문·기대 답·근거(문서 id와 원문 문장)를 "
    "적습니다. 근거 위치는 코드가 원문에서 다시 찾습니다.",
    "- 같은 답이 다른 문서에도 있으면 그 문장을 '대안 근거'로 적습니다"
    "(어느 쪽을 찾아도 정답으로 칩니다).",
    "- 버린 수만큼 같은 유형의 예비 문항을 위에서부터 채웁니다. 예비도 "
    "판정해 두면 그대로 씁니다.",
    "- 질문은 LLM(gemini-3.8-flash)이 만들고 규칙 필터를 통과한 것입니다. "
    "근거는 원문에서 찾은 문장입니다(2장 10문항은 사실표 값이 든 문장).",
]
COLUMNS = ["묶음", "id", "판정", "메모", "유형", "말투", "답 있음", "질문",
           "기대 답", "근거", "고친 질문", "고친 기대 답", "고친 근거"]


# ---- 후보 → 평가 항목, 그리고 고르기

def to_item(cand: Candidate, table: FactTable) -> EvalItem:
    """사실표 키를 붙인다(2장 판정에 씀)."""
    facts, outdated = fact_keys(cand.evidence, cand.answer, table)
    tags = {"type": cand.task.type, "style": cand.task.style,
            "source": "synth", "difficulty": difficulty(cand)}
    return EvalItem(cand.task.id, cand.question, cand.answer,
                    cand.evidence, cand.task.type != "답 없음", tags,
                    facts, outdated)


def fact_keys(
    evidence: list[Evidence], answer: str, table: FactTable
) -> tuple[list[str], list[str]]:
    """새 값은 인용과 기대 답에 함께 든 것만, 옛 값('_old')은 인용에
    든 것."""
    facts, outdated = [], []
    for e in evidence:
        for fact in _doc_facts(table, e.doc_id):
            if not contains(e.quote, fact.value):
                continue
            if fact.key.endswith("_old"):
                outdated.append(fact.key)
            elif contains(answer, fact.value):
                facts.append(fact.key)
    return facts, outdated


def _doc_facts(table: FactTable, doc_id: str):
    return [f for d in table.docs if d.id == doc_id for f in d.facts]


def first_doc(item: EvalItem) -> str | None:
    return item.evidence[0].doc_id if item.evidence else None


def select(
    items: list[EvalItem], seeds: list[EvalItem],
    quota: dict[str, int] = NEW_QUOTA,
) -> tuple[list[EvalItem], list[EvalItem]]:
    """유형마다 quota만큼(실제 말투를 먼저 60%), 나머지 앞 3개는 예비."""
    per_doc = Counter(first_doc(s) for s in seeds if s.evidence)
    chosen, reserve = [], []
    for kind in sorted(quota, key=ORDER.index):
        count = quota[kind]
        pool = [i for i in items if i.tags["type"] == kind]
        picked: list[EvalItem] = []

        def take(style: str | None, limit: int) -> None:
            for item in pool:
                doc = first_doc(item)
                if len(picked) >= limit:
                    return
                if item in picked or (style and item.tags["style"] != style):
                    continue
                if doc and per_doc[doc] >= DOC_CAP:
                    continue
                picked.append(item)
                per_doc[doc] += 1

        take("real", math.ceil(count * REAL_SHARE))
        take(None, count)
        chosen += picked
        reserve += [i for i in pool if i not in picked][:RESERVE]
    chosen.sort(key=lambda i: i.id)  # 시트는 후보 번호 순으로
    return chosen, reserve


# ---- 시트 쓰기

def evidence_text(item: EvalItem) -> str:
    return "\n".join(
        f"{e.doc_id} {e.start}–{e.end}{_group_mark(e)}: {e.quote}"
        for e in item.evidence
    )


def _group_mark(e: Evidence) -> str:
    """대안 근거면 ' (대안 g1)'처럼 묶음 이름을 붙인다."""
    return f" (대안 {e.group})" if e.group else ""


def sheet_row(group: str, item: EvalItem) -> dict:
    return {
        "묶음": group, "id": item.id, "판정": "", "메모": "",
        "유형": item.tags["type"], "말투": item.tags["style"],
        "답 있음": "예" if item.answerable else "아니요",
        "질문": item.question, "기대 답": item.answer,
        "근거": evidence_text(item),
        "고친 질문": "", "고친 기대 답": "", "고친 근거": "",
    }


def write_csv(path: Path, main: list[EvalItem], reserve: list[EvalItem]):
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않게
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        for group, items in (("본", main), ("예비", reserve)):
            for item in items:
                writer.writerow(sheet_row(group, item))


def write_markdown(
    path: Path, main: list[EvalItem], reserve: list[EvalItem],
    docs: dict[str, Doc], title: str,
) -> None:
    lines = [f"# {title}", "", *HOW_TO, "", "## 검토 기준", ""]
    lines += [f"{n}. {c}" for n, c in enumerate(CRITERIA, 1)]
    for heading, items in (("본 문항", main), ("예비 문항", reserve)):
        lines += ["", f"## {heading} ({len(items)}개)", ""]
        for item in items:
            lines += _markdown_item(item, docs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", "utf-8")


def _markdown_item(item: EvalItem, docs: dict[str, Doc]) -> list[str]:
    t = item.tags
    has = "답 있음" if item.answerable else "답 없음"
    lines = [f"### {item.id} · {t['type']} · {t['style']} · {has} "
             f"({t['source']})", "",
             f"- 질문: {item.question}", f"- 기대 답: {item.answer}"]
    for e in item.evidence:
        quote = " ".join(e.quote.split())
        lines.append(f"- 근거: {docs[e.doc_id].title}({e.doc_id} "
                     f"{e.start}–{e.end}{_group_mark(e)}) “{quote}”")
    if not item.evidence:
        lines.append("- 근거: 없음(답 없음 문항)")
    lines += ["- 판정: [ ] 유지  [ ] 고침  [ ] 버림", "- 메모: ", ""]
    return lines


# ---- 검토 결과 반영

class ReviewError(ValueError):
    """시트를 반영할 수 없을 때(판정 빠짐, 고친 근거를 못 찾음 등)."""


def read_review(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def apply_review(
    rows: list[dict], items: dict[str, EvalItem], docs: dict[str, Doc],
    table: FactTable | None = None,
) -> tuple[list[EvalItem], Counter]:
    """판정대로 남기고 고친다. 버린 만큼 같은 유형 예비로 채운다.
    table을 주면 고친 합성 문항의 사실표 키를 고친 답·근거로 다시 붙인다."""
    missing = [r["id"] for r in rows
               if r["묶음"] == "본" and r["판정"].strip() not in VERDICTS]
    if missing:
        more = " …" if len(missing) > 5 else ""
        raise ReviewError(f"판정이 빠졌습니다({len(missing)}개): "
                          + ", ".join(missing[:5]) + more)
    result, tally = [], Counter()
    for group in ("본", "예비"):
        for row in (r for r in rows if r["묶음"] == group):
            verdict = row["판정"].strip()
            keep = verdict in ("유지", "고침")
            if group == "예비" and not _short(row, rows, result):
                verdict, keep = "안 씀", False  # 채울 자리가 없다(판정 무관)
            if keep:
                result.append(_reviewed(items[row["id"]], row, docs,
                                        table))
            tally[f"{group} {verdict or '빈칸'}"] += 1
    return result, tally


def _short(row: dict, rows: list[dict], result: list[EvalItem]) -> bool:
    """이 유형의 본 문항 수보다 남은 문항이 적은가(예비로 채울 자리)."""
    kind = row["유형"]
    want = sum(r["묶음"] == "본" and r["유형"] == kind for r in rows)
    return sum(i.tags["type"] == kind for i in result) < want


def _reviewed(
    item: EvalItem, row: dict, docs: dict[str, Doc],
    table: FactTable | None = None,
) -> EvalItem:
    """고침이면 고친 칸을 반영한다. 근거는 위치를 다시 찾는다."""
    if row["판정"].strip() != "고침":
        return item
    lines = [ln.strip() for ln in row["고친 근거"].splitlines() if ln.strip()]
    alts = [ln for ln in lines if ln.startswith("+alt")]
    fixed = [ln for ln in lines if ln not in alts]  # 문서id: 원문 문장
    evidence = [_find(item, docs, *ln.split(":", 1)) for ln in fixed]
    evidence = evidence or list(item.evidence)  # 대안만 적었으면 그대로
    for line in alts:
        evidence = _add_alternative(item, evidence, line, docs)
    answer = row["고친 기대 답"].strip() or item.answer
    facts, outdated = item.facts, item.outdated
    if table is not None and item.tags["source"] == "synth":
        facts, outdated = fact_keys(evidence, answer, table)
    return EvalItem(
        item.id, row["고친 질문"].strip() or item.question, answer,
        evidence, item.answerable, item.tags, facts, outdated, item.expect,
    )


# 대안 근거 한 줄: +alt [근거 번호] 문서id "원문 문장"
_ALT = re.compile(r"\+alt(?:\s+(\d+))?\s+(\S+)\s+(.+)")


def _find(item: EvalItem, docs: dict[str, Doc], doc_id: str,
          quote: str = "") -> Evidence:
    """고친 근거 한 줄의 위치를 원문에서 찾는다."""
    doc = docs.get(doc_id.strip())
    found = make_evidence(doc, quote) if doc and quote.strip() else None
    if found is None:
        raise ReviewError(f"{item.id}: 고친 근거를 원문에서 찾지 "
                          f"못했습니다: {doc_id}: {quote.strip()}")
    return found


def _add_alternative(
    item: EvalItem, evidence: list[Evidence], line: str,
    docs: dict[str, Doc],
) -> list[Evidence]:
    """n번째 근거와 같은 group으로 대안 근거를 붙인다."""
    match = _ALT.fullmatch(line.strip())
    if match is None:
        raise ReviewError(f"{item.id}: 대안 근거 형식이 다릅니다: {line} "
                          '(+alt 문서id "원문 문장")')
    number, doc_id, quote = match.groups()
    if number is None and len(evidence) > 1:
        raise ReviewError(f"{item.id}: 근거가 {len(evidence)}개라 번호가 "
                          f'필요합니다: +alt 1 {doc_id} "…"')
    n = int(number or 1)
    if not 1 <= n <= len(evidence):
        raise ReviewError(f"{item.id}: {n}번째 근거가 없습니다: {line}")
    target = evidence[n - 1]
    group = target.group or f"g{n}"
    alt = replace(_find(item, docs, doc_id, quote), group=group)
    evidence = evidence.copy()
    evidence[n - 1] = replace(target, group=group)
    return evidence + [alt]
