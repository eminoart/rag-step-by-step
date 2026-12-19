"""사람 검토를 반영해 techdocs-v1을 동결한다(12장, 4장 절차 ⑤·⑥).

uv run python -m ragkit.labs.freeze_techdocs --reviewer 작가

evalsets/review/techdocs-v1-review.csv의 판정(유지·고침·버림)을 읽는다.
시트에 없는 문항은 기계 검사를 통과해 그대로 남는다. 고침은 고친
질문·기대 답을 넣고, 고친 유형·태그(버전)·근거가 있으면 바꾼다. 근거는
'문서id: 원문 문장'(한 줄에 하나)이고 위치는 원문에서 다시 찾는다.
버린 자리는 예비로 채우지 않는다. 이미 동결한 이름은 덮어쓰지 않는다.
"""

import argparse
import sys
from collections import Counter
from dataclasses import replace
from datetime import date

from ragkit.eval.evalset import (
    EVALSET_DIR, counts, make_evidence, write_evalset,
)
from ragkit.eval.review_sheet import read_review
from ragkit.labs.make_techdocs_evalset import SHEET
from ragkit.labs.techdocs import NAME, open_techdocs, read_docs

VERDICTS = ("유지", "고침", "버림")


def new_evidence(item, text: str, docs: dict) -> list:
    found = []
    for line in filter(None, (ln.strip() for ln in text.splitlines())):
        doc_id, _, quote = line.partition(":")
        doc = docs.get(doc_id.strip())
        e = make_evidence(doc, quote) if doc and quote.strip() else None
        if e is None:
            sys.exit(f"{item.id}: 고친 근거를 원문에서 찾지 못했습니다: "
                     f"{line}\n  '문서id: 원문 문장'으로 적으세요.")
        found.append(e)
    return found


def fixed(item, row: dict, docs: dict):
    kind = row.get("고친 유형", "").strip() or item.tags["type"]
    version = row.get("고친 태그", "").strip() or \
        (item.tags.get("version") or "-")
    tags = item.tags | {"type": kind,
                        "version": None if version == "-" else version}
    evidence = new_evidence(item, row.get("고친 근거", ""), docs)
    answerable = kind != "답 없음"
    if answerable and not (evidence or item.evidence):
        sys.exit(f"{item.id}: 답 있음으로 고쳤는데 근거가 없습니다.")
    return replace(item,
                   question=row["고친 질문"].strip() or item.question,
                   answer=row["고친 기대 답"].strip() or item.answer,
                   evidence=(evidence or item.evidence) if answerable
                   else [], answerable=answerable, tags=tags)


def apply(draft: list, rows: list[dict], docs: dict):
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
            item = fixed(item, row, docs)
            changes[item.id] = "고침"
        items.append(item)
    return items, tally, changes


def main() -> None:
    parser = argparse.ArgumentParser(description="검토 반영과 동결")
    parser.add_argument("--reviewer", required=True, help="검토한 사람")
    args = parser.parse_args()
    if (EVALSET_DIR / f"{NAME}.jsonl").exists():
        sys.exit(f"{NAME}은 이미 동결했습니다. 고치려면 새 이름으로.")
    docs = read_docs()
    draft, meta = open_techdocs(docs, f"{NAME}-draft")
    items, tally, changes = apply(draft, read_review(SHEET),
                                  {d.id: d for d in docs})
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
    print(f"[저장] {path}, {path.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
