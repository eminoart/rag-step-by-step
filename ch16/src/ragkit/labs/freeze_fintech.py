"""사람 검토를 반영해 fintech-v1을 동결한다(7장, 4장 절차 ⑤·⑥).

uv run python -m ragkit.labs.freeze_fintech --reviewer 작가

evalsets/review/fintech-v1-review.csv의 판정(유지·고침·버림)을 읽는다.
시트에 없는 문항은 사실표 검산을 통과해 그대로 남는다. 고침은 고친
질문·기대 답을 넣고, 고친 유형·근거가 있으면 바꾼다('답 없음'인데
문서에 답이 있던 문항). 고친 기대 답에 근거 값이 없으면 멈춘다.
버린 자리는 예비로 채우지 않는다(예비는 사람이 보지 않은 문항).
이미 동결한 이름은 덮어쓰지 않는다.
"""

import argparse
import sys
from collections import Counter
from dataclasses import replace
from datetime import date

from ragkit.eval.evalset import EVALSET_DIR, counts, write_evalset
from ragkit.eval.fintech_set import load_fin_facts, value_evidence
from ragkit.eval.review_sheet import read_review
from ragkit.facts import contains
from ragkit.labs.fintech import FACTS_FILE, FIN_DIR, open_fintech
from ragkit.labs.make_fintech_evalset import NAME, REVIEW_DIR
from ragkit.parse import read_folder

VERDICTS = ("유지", "고침", "버림")
TAGS = {"표 근거": "table", "조항 번호": "article", "다중 홉": "hops"}


def new_evidence(item, text: str, docs: dict) -> list:
    """'문서id 위치: 값'(여럿이면 '; ')을 값 근거로. 값이 든 줄을 찾는다."""
    found = []
    for part in filter(None, (p.strip() for p in text.split(";"))):
        doc_id, _, rest = part.partition(" ")
        place, _, value = rest.partition(":")
        if doc_id not in docs or not value.strip():
            sys.exit(f"{item.id}: 고친 근거 형식이 다릅니다: {part}\n"
                     "  '문서id 위치: 값'으로 적으세요.")
        fact = {"key": item.id, "value": value.strip(),
                "article": place.strip()}
        try:
            found.append(value_evidence(fact, docs[doc_id]))
        except ValueError:
            sys.exit(f"{item.id}: {doc_id}에서 값 '{value.strip()}'을 "
                     "찾지 못했습니다.")
    return found


def new_tags(item, row: dict) -> dict:
    """고친 유형·태그(예: '표 근거', '표 근거·다중 홉')."""
    kind = row.get("고친 유형", "").strip()
    if not kind:
        return item.tags
    names = row.get("고친 태그", "").split("·")
    flags = {key: name in names for name, key in TAGS.items()}
    return item.tags | {"type": kind} | flags


def fact_keys(evidence: list, fact_list: list[dict]) -> list[str]:
    """근거와 문서·값이 같은 사실표 키(있으면)."""
    return [f["key"] for e in evidence for f in fact_list
            if f["doc_id"] == e.doc_id and f["value"] == e.value
            and f.get("status") != "superseded"]


def fixed(item, row: dict, docs: dict, fact_list: list[dict]):
    """고침: 고친 칸을 넣고, 기대 답에 근거 값이 남았는지 다시 본다."""
    question = row["고친 질문"].strip() or item.question
    answer = row["고친 기대 답"].strip() or item.answer
    evidence = new_evidence(item, row.get("고친 근거", ""), docs)
    tags = new_tags(item, row)
    answerable = tags["type"] != "답 없음"
    if answerable and not (evidence or item.evidence):
        sys.exit(f"{item.id}: 답 있음으로 고쳤는데 근거가 없습니다. "
                 "고친 근거 칸을 채우세요.")
    evidence = evidence or item.evidence
    lost = [e.value for e in evidence
            if e.value and not contains(answer, e.value)]
    if lost:
        sys.exit(f"{item.id}: 고친 기대 답에 근거 값({', '.join(lost)})이 "
                 "없습니다. 값을 넣거나 버림으로 적으세요.")
    keys = fact_keys(evidence, fact_list) or item.facts
    return replace(item, question=question, answer=answer,
                   evidence=evidence, answerable=answerable, tags=tags,
                   facts=keys)


def apply(draft: list, rows: list[dict], docs: dict, fact_list: list):
    by_row = {r["id"]: r for r in rows}
    blank = [r["id"] for r in rows if r["판정"].strip() not in VERDICTS]
    if blank:
        sys.exit("판정이 빠졌거나 틀렸습니다: " + ", ".join(blank)
                 + "\n  유지·고침·버림 중 하나를 적으세요.")
    items, tally, changes = [], Counter(), {}
    for item in draft:
        row = by_row.get(item.id)
        verdict = row["판정"].strip() if row else "자동 유지"
        tally[verdict] += 1
        if verdict == "버림":
            changes[item.id] = "버림"
            continue
        if verdict == "고침":
            new = fixed(item, row, docs, fact_list)
            kinds = item.tags["type"], new.tags["type"]
            changes[item.id] = " → ".join(kinds) if kinds[0] != kinds[1] \
                else "고침"
            item = new
        items.append(item)
    return items, tally, changes


def main() -> None:
    parser = argparse.ArgumentParser(description="검토 반영과 동결")
    parser.add_argument("--reviewer", required=True, help="검토한 사람")
    args = parser.parse_args()
    sheet = REVIEW_DIR / f"{NAME}-review.csv"
    if (EVALSET_DIR / f"{NAME}.jsonl").exists():
        sys.exit(f"{NAME}은 이미 동결했습니다. 고치려면 새 이름으로.")
    draft, meta = open_fintech(f"{NAME}-draft")
    docs = {d.id: d for d in read_folder(FIN_DIR)}
    _, fact_list, _ = load_fin_facts(FACTS_FILE)
    items, tally, changes = apply(draft, read_review(sheet), docs,
                                  fact_list)
    print("[검토] " + ", ".join(f"{k} {v}" for k, v in tally.items()))
    for item_id, change in changes.items():
        print(f"  {item_id}: {change}")
    c = counts(items)
    kinds = ", ".join(f"{k} {v}" for k, v in c["by_type"].items())
    print(f"[동결] {c['items']}문항({kinds}), 답 있음 {c['answerable']}"
          f", 실제 말투 {c['real_style']}")
    meta = meta | {"status": "frozen", "reviewer": args.reviewer,
                   "reviewed": date.today().isoformat(),
                   "review": dict(tally), "changes": changes,
                   "from": f"{NAME}-draft"}
    meta.pop("name", None)
    path = write_evalset(NAME, items, meta)
    frozen = path.with_suffix(".meta.json")
    print(f"[저장] {path}, {frozen}")


if __name__ == "__main__":
    main()
