"""사람 라벨 시트 30건 만들기(6장, 결정 day5-7·14).

uv run python -m ragkit.labs.label_sheet

5장 1부 최종 답(③ 구조화 출력) 60개에서 묶음을 나눠 30개를 뽑는다
(시드 0). 쉬운 문항만 뽑으면 일치도가 부풀어서, 4장이 사람에게 넘긴
문항을 일부러 넣는다.
  4장 맞음 12 · 4장 '맞음?'·틀림 8(q04·q06 포함) · 판정 불가 5 · 거절 5
30개를 보정용 10·확인용 20으로 나눈다(q04·q06은 확인용).
결정 14로 사람은 30건을 다 매기지 않는다. 저자 A가 매긴 8건만 작은
확인 표본으로 쓰고, 30건 모두는 두 채점기(Gemini·GPT)가 매긴다.
두 번째 저자(B)의 겹침 시트는 만들지 않는다.
시트: evalsets/review/policy-v1-judge-labels-A.csv(30)와 md
"""

import argparse
import sys
from pathlib import Path

from ragkit.eval.harness import answerable
from ragkit.eval.labels import (
    CALIBRATE, VALIDATE, Label, LabelError, draw, read_labels,
    save_sample, sheet_order, split, write_csv, write_markdown,
)
from ragkit.facts import load_facts
from ragkit.labs.answer_check import check, loose_facts
from ragkit.labs.answer_runs import Row, Setup, prepare
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.evaluate import EVAL_CACHE
from ragkit.labs.grading import FINAL, block, cited, run_variant
from ragkit.labs.rag import CACHE_NAME
from ragkit.pipeline import embed_chunks

REVIEW = Path("evalsets/review")
NAME = "policy-v1-judge"
SAMPLE_FILE = REVIEW / f"{NAME}-sample.json"
QUOTA = {"4장 '맞음?'·틀림": 8, "4장 맞음": 12, "판정 불가": 5,
         "거절": 5}
MUST = ("q04", "q06")  # 4장이 사람에게 넘긴 두 문항
N_CALIBRATE = 10
SHEETS = {"A": "저자 A(30건 중 8건만 매김)"}
NOTES = [
    "- 결정 14(5일차): 30건을 다 매기지 않습니다. 저자 A가 매긴 "
    "8건만 사람 확인 표본으로 쓰고, 30건 모두는 두 채점기(Gemini·"
    "GPT)가 매깁니다. 빈 줄은 빈 채로 둡니다.",
]


def sheet_path(who: str, suffix: str = ".csv") -> Path:
    return REVIEW / f"{NAME}-labels-{who}{suffix}"


def chapter4_labels(setup: Setup) -> dict[str, str]:
    """4장 labels.answer_check의 판정(맞음·맞음?·틀림*·판정 불가)."""
    llm = cached_gemini("ch04-answers", costs=setup.costs,
                        reuse=(CACHE_NAME, EVAL_CACHE))
    with friendly_errors():
        vectors = embed_chunks(llm, setup.chunks)
        rows = check(llm, answerable(setup.items), setup.chunks, vectors,
                     loose_facts(load_facts()), setup.docs)
    return {r["item"].id: r["label"] + ("?" if r["review"] else "")
            for r in rows}


def pools(ch4: dict[str, str], final: list[Row]) -> dict[str, list[str]]:
    doubt = {i for i, label in ch4.items()
             if label.endswith("?") or label.startswith("틀림")}
    doubt |= {r.item.id for r in final
              if r.label in ("틀림", "결론 어긋남", "지어냄")}
    return {
        "4장 '맞음?'·틀림": sorted(doubt),
        "4장 맞음": sorted(i for i, label in ch4.items()
                        if label.rstrip("*") == "맞음" and i not in doubt),
        "판정 불가": sorted(i for i, label in ch4.items()
                        if label == "판정 불가"),
        "거절": sorted(r.item.id for r in final if r.refused),
    }


def sheet_row(n: int, row: Row, setup: Setup) -> dict:
    titles = setup.titles()
    chunks = "\n\n".join(block(m, h, titles) for m, h in cited(setup, row))
    return {"번호": n, "id": row.item.id, "질문": row.item.question,
            "기대 답": row.item.answer, "답": row.text,
            "인용 청크": chunks if not row.refused else "(거절: 인용 없음)",
            "정답성": "", "충실도": "", "이유": ""}


def already_labeled() -> list[str]:
    """이미 라벨이 든 시트(덮어쓰면 작가의 라벨이 사라진다)."""
    found = []
    for who in SHEETS:
        path = sheet_path(who)
        if not path.exists():
            continue
        try:
            labels = read_labels(path).values()
        except LabelError:  # 틀린 값이라도 무언가 적혀 있다
            labels = [Label("?", "?", "")]
        if any(lb.correct or lb.faith for lb in labels):
            found.append(str(path))
    return found


def make_sample(setup: Setup, final: list[Row]) -> dict:
    groups = draw(pools(chapter4_labels(setup), final), QUOTA, MUST)
    where = split(groups, N_CALIBRATE, keep=MUST)
    order = sheet_order([i for ids in groups.values() for i in ids])
    group_of = {i: g for g, ids in groups.items() for i in ids}
    items = [{"id": i, "group": group_of[i], "split": where[i],
              "sheets": list(SHEETS)}
             for i in order]
    return {"seed": 0, "answers": f"5장 1부 최종({FINAL}, LLM만)",
            "quota": QUOTA, "items": items}


def write_sheets(setup: Setup, final: list[Row], sample: dict) -> None:
    by_id = {r.item.id: r for r in final}
    for who, title in SHEETS.items():
        ids = [s["id"] for s in sample["items"] if who in s["sheets"]]
        rows = [sheet_row(n, by_id[i], setup)
                for n, i in enumerate(ids, 1)]
        write_csv(sheet_path(who), rows)
        write_markdown(sheet_path(who, ".md"), rows,
                       f"policy-v1 채점 라벨 시트: {title}", NOTES)
        print(f"[시트 {who}] {sheet_path(who)} ({len(rows)}건), "
              f"읽기용 {sheet_path(who, '.md')}")


def print_sample(sample: dict) -> None:
    items = sample["items"]
    for group in QUOTA:
        ids = [s["id"] for s in items if s["group"] == group]
        cal = sum(s["split"] == CALIBRATE for s in items
                  if s["group"] == group)
        print(f"  {group} {len(ids)} (보정 {cal}·확인 {len(ids) - cal}): "
              + ", ".join(sorted(ids)))
    n_val = sum(s["split"] == VALIDATE for s in items)
    print(f"[나눔] 보정용 {len(items) - n_val} · 확인용 {n_val}")


def main() -> None:
    parser = argparse.ArgumentParser(description="사람 라벨 시트 만들기")
    parser.add_argument("--force", action="store_true",
                        help="라벨이 든 시트도 새로 씀(라벨이 지워짐)")
    args = parser.parse_args()
    filled = already_labeled()
    if filled and not args.force:
        sys.exit("이미 라벨이 든 시트가 있어 새로 쓰지 않습니다: "
                 + ", ".join(filled) + "\n  일치도는 labs.agreement로 "
                 "봅니다. 정말 새로 쓰려면 --force")
    setup = prepare()
    final = run_variant(setup, FINAL)
    sample = make_sample(setup, final)
    print("[표본] 5장 1부 최종 답 60개 중 30개, 시드 0, 묶음별:")
    print_sample(sample)
    save_sample(SAMPLE_FILE, sample)
    print(f"[표본 파일] {SAMPLE_FILE} (묶음·나눔, 시트에는 싣지 않음)")
    write_sheets(setup, final, sample)
    print("[시트에 없는 것] 채점기 판정·이유, 4장 판정, 묶음, 보정/확인")


if __name__ == "__main__":
    main()
