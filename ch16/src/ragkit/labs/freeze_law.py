"""사람 검토를 반영해 law-v1을 동결한다(14장, 4장 절차 ⑤·⑥).

uv run python -m ragkit.labs.freeze_law --reviewer 편집장

evalsets/review/law-v1-review.csv의 판정(유지·고침·버림)을 읽는다.
본 문항은 모두 판정해야 한다. 고침은 고친 질문·기대 답을 넣고, 고친
유형·근거가 있으면 바꾼다. 근거는 '조문id | 원문 문장'(한 줄에 하나)
이고 위치는 원문에서 다시 찾는다.

동결 규칙(1차 검토 뒤 편집장 결정으로 고침)
  law-v1 = 본 문항 중 유지·고침
         + 버린 본 문항 자리(단일 홉·답 없음)는 같은 유형 예비 가운데
           유지·고침으로 판정한 것을 위에서부터
         + 예비·추가 묶음에서 (고친 뒤) 다중 홉이고 유지·고침인 것 전부
  유형은 고친 유형 기준이다. 판정 안 한 예비·추가는 쓰지 않는다.
  다중 홉이 MULTI_TARGET보다 적으면 [주의]를 찍는다(1차 검토에서 다중
  홉 대부분이 단일 홉으로 바뀌어 추가 묶음을 만들었다).
이미 동결한 이름은 덮어쓰지 않는다. 그래프 코드보다 먼저 동결한다
(day11 결정 3).
"""

import argparse
import sys
from collections import Counter
from dataclasses import replace
from datetime import date

from ragkit.eval.evalset import (
    EVALSET_DIR, DocsChangedError, FrozenChangedError, check_docs, counts,
    load_evalset, make_evidence, read_items, write_evalset,
)
from ragkit.eval.law_set import MULTI, NONE, SINGLE
from ragkit.eval.review_sheet import read_review
from ragkit.labs.make_law_evalset import NAME, REVIEW_DIR, SHEET
from ragkit.labs.make_law_extra import load_extra
from ragkit.law import level_of, read_laws

VERDICTS = ("유지", "고침", "버림")
TYPES = (MULTI, SINGLE, NONE)
MULTI_TARGET = 25  # 동결본 다중 홉 목표(편집장 결정, 1차 검토 뒤)


def new_evidence(item, text: str, docs: dict) -> list:
    found = []
    for line in filter(None, (ln.strip() for ln in text.splitlines())):
        article, _, quote = line.partition("|")
        doc = docs.get(article.strip())
        e = make_evidence(doc, quote) if doc and quote.strip() else None
        if e is None:
            sys.exit(f"{item.id}: 고친 근거를 원문에서 찾지 못했습니다: "
                     f"{line}\n  '조문id | 원문 문장'으로 적으세요.")
        found.append(e)
    return found


def fixed(item, row: dict, docs: dict):
    kind = row.get("고친 유형", "").strip() or item.tags["type"]
    if kind not in TYPES:
        sys.exit(f"{item.id}: 고친 유형은 {', '.join(TYPES)} 중 하나.")
    evidence = new_evidence(item, row.get("고친 근거", ""), docs) \
        or item.evidence
    if kind == NONE:
        evidence = []
    articles = list(dict.fromkeys(e.doc_id for e in evidence))
    if kind == MULTI and len(articles) < 2:
        sys.exit(f"{item.id}: 다중 홉은 근거 조문이 둘 이상이어야 합니다.")
    if kind != NONE and not evidence:
        sys.exit(f"{item.id}: 답 있음으로 고쳤는데 근거가 없습니다.")
    levels = {level_of(a) for a in articles}
    tags = item.tags | {"type": kind, "articles": articles,
                        "delegation": len(levels) > 1}
    return replace(item,
                   question=row["고친 질문"].strip() or item.question,
                   answer=row["고친 기대 답"].strip() or item.answer,
                   evidence=evidence, answerable=kind != NONE, tags=tags)


def judged(rows: list[dict], group: str) -> list[dict]:
    return [r for r in rows if r["묶음"] == group]


def verdict_of(row: dict | None) -> str:
    return (row or {}).get("판정", "").strip()


def apply(draft: list, reserve: list, extra: list, rows: list[dict],
          docs: dict):
    blank = [r["id"] for r in judged(rows, "본")
             if r["판정"].strip() not in VERDICTS]
    if blank:
        more = " …" if len(blank) > 5 else ""
        sys.exit(f"판정이 빠졌거나 틀렸습니다({len(blank)}개): "
                 + ", ".join(blank[:5]) + more
                 + f"\n  {SHEET}의 판정 칸에 유지·고침·버림 중 하나를 "
                 "적으세요.")
    by_row = {r["id"]: r for r in rows}
    kept, dropped, tally, changes = [], [], Counter(), {}
    for item in draft:
        verdict = verdict_of(by_row[item.id])
        tally[verdict] += 1
        if verdict == "버림":
            changes[item.id] = "버림"
            dropped.append(item.tags["type"])
            continue
        if verdict == "고침":
            item = fixed(item, by_row[item.id], docs)
            changes[item.id] = "고침"
        kept.append(item)
    spare = judged_items(reserve, "예비", by_row, docs)
    for item in fill(dropped, spare):
        tally["예비로 채움"] += 1
        changes[item.id] = "예비로 채움"
        kept.append(item)
    used = {i.id for i in kept}
    more = [i for i in spare if i.id not in used] + \
        judged_items(extra, "추가", by_row, docs)
    for item in more:
        if item.tags["type"] == MULTI:
            tally[f"다중 홉 덧붙임({group_of(item, by_row)})"] += 1
            changes[item.id] = "다중 홉 덧붙임"
            kept.append(item)
    return kept, tally, changes


def group_of(item, by_row: dict) -> str:
    return by_row[item.id]["묶음"]


def judged_items(items: list, group: str, by_row: dict,
                 docs: dict) -> list:
    """예비·추가 가운데 유지·고침으로 판정한 것(고침은 반영해서)."""
    found = []
    for item in items:
        row = by_row.get(item.id)
        verdict = verdict_of(row)
        if verdict not in ("유지", "고침") or row["묶음"] != group:
            continue
        if verdict == "고침":
            item = fixed(item, row, docs)
        found.append(item)
    return found


def fill(dropped: list[str], spare: list) -> list:
    """버린 본 문항 자리를 같은 유형 예비로 위에서부터. 다중 홉은 뒤에서
    전부 덧붙이므로 여기서 채우지 않는다."""
    need = Counter(t for t in dropped if t != MULTI)
    added = []
    for item in spare:
        kind = item.tags["type"]
        if need[kind] > 0:
            need[kind] -= 1
            added.append(item)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description="검토 반영과 동결")
    parser.add_argument("--reviewer", required=True, help="검토한 사람")
    args = parser.parse_args()
    if (EVALSET_DIR / f"{NAME}.jsonl").exists():
        sys.exit(f"{NAME}은 이미 동결했습니다. 고치려면 새 이름으로.")
    _, articles = read_laws()
    try:
        draft, meta = load_evalset(f"{NAME}-draft")
        check_docs(draft, meta, articles)
    except (FrozenChangedError, DocsChangedError) as e:
        sys.exit(str(e))
    reserve = read_items(REVIEW_DIR / f"{NAME}-reserve.jsonl")
    items, tally, changes = apply(draft, reserve, load_extra(),
                                  read_review(SHEET),
                                  {d.id: d for d in articles})
    print("[검토] " + ", ".join(f"{k} {v}" for k, v in tally.items()))
    for change in dict.fromkeys(changes.values()):
        ids = [i for i, c in changes.items() if c == change]
        print(f"  {change} {len(ids)}: " + ", ".join(ids))
    c = counts(items)
    kinds = ", ".join(f"{k} {v}" for k, v in c["by_type"].items())
    deleg = sum(i.tags["delegation"] for i in items)
    print(f"[동결] {c['items']}문항({kinds}), 위임 {deleg}, 답 있음 "
          f"{c['answerable']}, 실제 말투 {c['real_style']}")
    multi = c["by_type"].get(MULTI, 0)
    if multi < MULTI_TARGET:
        print(f"[주의] 다중 홉 {multi}개 < 목표 {MULTI_TARGET}개. 추가 "
              "묶음을 더 판정하거나 더 만드세요(동결은 그대로 함)")
    meta = meta | {"status": "frozen", "reviewer": args.reviewer,
                   "reviewed": date.today().isoformat(),
                   "review": dict(tally), "changes": changes,
                   "from": f"{NAME}-draft"}
    meta.pop("name", None)
    path = write_evalset(NAME, items, meta)
    print(f"[저장] {path}, {path.with_suffix('.meta.json')}")


if __name__ == "__main__":
    main()
