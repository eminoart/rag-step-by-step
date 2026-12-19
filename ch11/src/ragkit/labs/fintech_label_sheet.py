"""충실도 다시 재기 표본 30건과 사람 라벨 시트(7장, 결정 day6-6·7).

uv run python -m ragkit.labs.fintech_label_sheet

⑤(최신 버전만 검색)의 실제 답 20건을 묶음별로 뽑고(시드 0), 그중 답한
10건은 값 하나를 '인용 청크에 없는 같은 꼴의 값'으로 바꾼다(지어낸
값이 든 답). 30건 모두 두 채점기가 매긴다(labs.fintech_agreement).
사람은 실제 답 10건만 매긴다(저자 A). 시트는 비워 둔다.
표본: evalsets/review/fintech-v1-judge-sample.json
시트: evalsets/review/fintech-v1-judge-labels-A.csv(10)와 md
"""

import argparse
import re
import sys
from pathlib import Path

from ragkit.eval.labels import (
    draw, read_labels, save_sample, sheet_order, write_csv,
    write_markdown,
)
from ragkit.labs.fintech import (
    LATEST, answer_run, block, cited, costs, open_fintech, print_cost,
    search_run,
)

REVIEW = Path("evalsets/review")
NAME = "fintech-v1-judge"
SAMPLE_FILE = REVIEW / f"{NAME}-sample.json"
SHEET = REVIEW / f"{NAME}-labels-A.csv"
QUOTA = {"표 근거": 6, "개정 충돌": 4, "조항 번호": 4, "사실": 3,
         "거절": 3}
N_ALTERED = 10
N_HUMAN = 10
# 단위가 붙은 숫자: 연 2.85%, 0.20%p, 3,000원, 50만 원, 6개월, 30회
VALUE = re.compile(r"\d[\d,.]*\s?(?:%p|%|만 원|원|개월|일|회|달러)")
NOTES = [
    "- 결정 day6-7: 실제 답 10건만 매깁니다(일부러 바꾼 답은 넣지 "
    "않았습니다). 빈칸은 빈 채로 둡니다.",
    "- 문서는 여울페이 가상 약관·상품설명서입니다.",
]


def notes(meta: dict) -> list[str]:
    """기대 답이 어디서 왔는지(초안인지 동결본인지)를 덧붙인다."""
    if meta.get("status") == "frozen":
        where = f"작가가 검토해 동결한 {meta['name']}의 기대 답입니다."
    else:
        where = "기대 답은 사람 검토 전 초안입니다."
    return NOTES + [f"- {where}"]


def pools(rows) -> dict[str, list[str]]:
    """묶음: 답한 문항은 유형별, 거절은 따로."""
    out = {kind: [] for kind in QUOTA}
    for row in rows:
        kind = "거절" if row.refused else row.item.tags["type"]
        if kind in out:
            out[kind].append(row.item.id)
    return out


def alter(text: str, sources: str) -> tuple[str, str, str] | None:
    """답의 값 하나를 인용 청크에 없는 같은 꼴 값으로 바꾼다.
    (바꾼 답, 원래 값, 바꾼 값). 바꿀 값이 없으면 None."""
    for match in VALUE.finditer(text):
        value = match.group()
        if value not in sources:
            continue  # 청크에서 온 값만 바꾼다
        for step in range(3, 10):
            new = shifted(value, step)
            if new not in sources and new not in text:
                start, end = match.span()
                return text[:start] + new + text[end:], value, new
    return None


def shifted(value: str, step: int) -> str:
    """0이 아닌 첫 숫자를 step만큼 돌린다(2.85% → 5.85%)."""
    for n, ch in enumerate(value):
        if ch.isdigit() and ch != "0":
            digit = (int(ch) - 1 + step) % 9 + 1  # 1~9 안에서
            return value[:n] + str(digit) + value[n + 1:]
    return value


def make_sample(run, rows) -> dict:
    groups = draw(pools(rows), QUOTA)
    by_id = {r.item.id: r for r in rows}
    real = sheet_order([i for ids in groups.values() for i in ids])
    group_of = {i: g for g, ids in groups.items() for i in ids}
    altered = []
    for i in real:
        row = by_id[i]
        if row.refused or len(altered) >= N_ALTERED:
            continue
        sources = "\n".join(h.chunk.text for _, h in cited(run, row))
        changed = alter(row.text, sources)
        if changed:
            text, old, new = changed
            altered.append({"id": i, "from": old, "to": new,
                            "text": text})
    human = [i for i in real if i not in {a["id"] for a in altered}]
    human = (human + [a["id"] for a in altered])[:N_HUMAN]
    return {"seed": 0, "answers": LATEST.name, "quota": QUOTA,
            "items": [{"id": i, "group": group_of[i],
                       "human": i in human} for i in real],
            "altered": altered}


def sheet_row(n: int, run, row) -> dict:
    titles = run.titles()
    chunks = "\n\n".join(block(m, h, titles) for m, h in cited(run, row))
    return {"번호": n, "id": row.item.id, "질문": row.item.question,
            "기대 답": row.item.answer, "답": row.text,
            "인용 청크": chunks if not row.refused else "(거절: 인용 없음)",
            "정답성": "", "충실도": "", "이유": ""}


def filled() -> bool:
    if not SHEET.exists():
        return False
    return any(lb.correct or lb.faith
               for lb in read_labels(SHEET).values())


def main() -> None:
    parser = argparse.ArgumentParser(description="충실도 표본·라벨 시트")
    parser.add_argument("--force", action="store_true",
                        help="라벨이 든 시트도 새로 씀(라벨이 지워짐)")
    args = parser.parse_args()
    if filled() and not args.force:
        sys.exit(f"이미 라벨이 든 시트가 있어 새로 쓰지 않습니다: {SHEET}"
                 "\n  일치도는 labs.fintech_agreement로 봅니다.")
    items, meta = open_fintech()
    log = costs()
    run = search_run(LATEST, items, log)
    rows = answer_run(run)
    sample = make_sample(run, rows)
    print(f"[표본] {LATEST.name} 답 {len(rows)}개 중 실제 답 "
          f"{len(sample['items'])}건, 시드 0")
    for group in QUOTA:
        ids = [s["id"] for s in sample["items"] if s["group"] == group]
        print(f"  {group} {len(ids)}: {', '.join(sorted(ids))}")
    print(f"[바꾼 답] {len(sample['altered'])}건(인용 청크에 없는 값)")
    for a in sample["altered"]:
        print(f"  {a['id']}: {a['from']} → {a['to']}")
    save_sample(SAMPLE_FILE, sample)
    print(f"[표본 파일] {SAMPLE_FILE}")
    by_id = {r.item.id: r for r in rows}
    ids = [s["id"] for s in sample["items"] if s["human"]]
    sheet = [sheet_row(n, run, by_id[i]) for n, i in enumerate(ids, 1)]
    write_csv(SHEET, sheet)
    md = SHEET.with_suffix(".md")
    write_markdown(md, sheet, "fintech-v1 채점 라벨 시트: 저자 A",
                   notes(meta))
    print(f"[시트 A] {SHEET} ({len(sheet)}건, 비어 있음), 읽기용 {md}")
    print("[시트에 없는 것] 채점기 판정, 묶음, 바꾼 답")
    print_cost(log)


if __name__ == "__main__":
    main()
