"""2부 평가 세트 초안 fintech-v1-draft를 만든다(7장, 4장 절차 재실행).

uv run python -m ragkit.labs.make_fintech_evalset

① 사실 뽑기(시드 0) → ② gemini-3.8-flash로 후보 132개 합성 →
③ 사실표 자동 검산 + 4장 중복 필터 → ④ 고르기(80문항) →
⑤ 사람 검토 시트(기계가 못 거르는 문항만). 합성 응답은
cache/ch07-synth.jsonl에서 재생된다(책과 같으면 키 불필요).

만드는 파일(evalsets/):
  fintech-v1-draft.jsonl·.meta.json   사람 검토 전 초안
  review/fintech-v1-review.csv·.md    검토 시트(검토 대상만)
  review/fintech-v1-summary.md        작가가 채팅에서 볼 요약 표
  review/fintech-v1-candidates.jsonl  후보 전부와 탈락 이유
  review/fintech-v1-reserve.jsonl     예비 문항
검토를 마치면 labs.freeze_fintech로 fintech-v1을 동결한다. 판정이 든
시트가 있으면 그대로 두고 새 빈 시트를 review/fintech-v1-review-new.csv
(.md)와 fintech-v1-summary-new.md에 쓴다(4장과 같음).
"""

import csv
import json
from collections import Counter
from datetime import date
from pathlib import Path

from ragkit.config import SYNTH_MODEL
from ragkit.eval.evalset import EVALSET_DIR, save_items, write_evalset
from ragkit.eval.filters import DUPLICATE_COS, duplicate_filter, tally
from ragkit.eval.fintech_set import (
    PLAN, QUOTA, SEED, check, files_hash, load_fin_facts, prompt_hash,
    sample_tasks, select, synthesize,
)
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.fintech import FACTS_FILE, FIN_DIR, NAME
from ragkit.labs.make_evalset import synth_gemini
from ragkit.parse import read_folder

SYNTH_CACHE = "ch07-synth"
REVIEW_DIR = EVALSET_DIR / "review"
SHEET = REVIEW_DIR / f"{NAME}-review.csv"
COLUMNS = ["번호", "id", "판정", "메모", "유형", "태그", "말투", "질문",
           "기대 답", "근거", "왜 사람이 보나", "고친 질문", "고친 기대 답",
           "고친 유형", "고친 태그", "고친 근거"]
VERDICTS = ("유지", "고침", "버림")


def tag_text(item) -> str:
    t = item.tags
    names = [n for n, k in (("표 근거", "table"), ("조항 번호", "article"),
                            ("다중 홉", "hops")) if t.get(k)]
    return "·".join(names) or "-"


def evidence_text(item) -> str:
    if not item.evidence:
        return "없음(답 없음 문항)"
    return "; ".join(f"{e.doc_id} {e.where}: {e.value}"
                     for e in item.evidence)


def sheet_rows(chosen) -> list[dict]:
    rows = []
    for n, c in enumerate([c for c in chosen if c.flags], 1):
        item = c.item
        rows.append({"번호": n, "id": item.id, "판정": "", "메모": "",
                     "유형": item.tags["type"], "태그": tag_text(item),
                     "말투": item.tags["style"], "질문": item.question,
                     "기대 답": item.answer, "근거": evidence_text(item),
                     "왜 사람이 보나": " / ".join(c.flags),
                     "고친 질문": "", "고친 기대 답": "", "고친 유형": "",
                     "고친 태그": "", "고친 근거": ""})
    return rows


def filled(path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        return sum(bool(r["판정"].strip()) for r in csv.DictReader(f))


def sheet_path() -> Path:
    """판정이 든 시트는 덮어쓰지 않고 새 빈 시트를 -new로(4장과 같음)."""
    done = filled(SHEET)
    if not done:
        return SHEET
    new = SHEET.with_name(f"{NAME}-review-new.csv")
    print(f"[검토 시트] 이미 검토한 시트가 있어(판정 {done}개) 새 빈 "
          f"시트를 {new}(.md)에 씁니다.\n  검토한 {SHEET}는 그대로 둡니다.")
    return new


def verdict_line(r: dict) -> str:
    """읽기용 md의 판정 줄: 비었으면 고를 칸, 찼으면 판정과 고친 칸."""
    if not r["판정"].strip():
        return "- 판정: [ ] 유지  [ ] 고침  [ ] 버림"
    line = f"- 판정: **{r['판정']}**" + (f" ({r['메모']})" if r["메모"]
                                       else "")
    for key in ("고친 유형", "고친 태그", "고친 근거", "고친 기대 답"):
        if r.get(key, "").strip():
            line += f"\n  - {key}: {r[key]}"
    return line


def write_sheet(rows: list[dict], sheet: Path = SHEET) -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# fintech-v1 검토 시트(기계가 못 거르는 문항만)", "",
             "- 판정은 CSV의 판정 칸에 유지·고침·버림 중 하나를 적습니다. "
             "이 md는 읽기용입니다.",
             "- 고침이면 고친 질문·고친 기대 답 칸을 채웁니다. 기대 답에는 "
             "근거의 값이 글자 그대로 있어야 합니다(동결 때 다시 검산).",
             "- 답 없음 문항에 문서 답이 있으면 고침으로 적고 고친 유형·"
             "고친 태그·고친 근거('문서id 위치: 값', 여럿이면 '; ')를 "
             "채웁니다.",
             "- 여기 없는 문항은 사실표 검산을 통과해 자동으로 남깁니다.",
             "- 버린 자리는 예비로 채우지 않습니다(예비는 사람이 안 봄).",
             ""]
    for r in rows:
        lines += [f"## {r['번호']}. {r['id']} · {r['유형']} · {r['태그']} "
                  f"· {r['말투']}", "", f"- 질문: {r['질문']}",
                  f"- 기대 답: {r['기대 답']}", f"- 근거: {r['근거']}",
                  f"- 왜 사람이 보나: {r['왜 사람이 보나']}",
                  verdict_line(r), ""]
    sheet.with_suffix(".md").write_text("\n".join(lines) + "\n", "utf-8")


def short(text: str, width: int) -> str:
    text = " ".join(text.split()).replace("|", "/")
    return text if len(text) <= width else text[:width - 1] + "…"


def write_summary(rows: list[dict], counts: dict, path: Path) -> None:
    """작가가 채팅에서 한눈에 볼 표(질문·기대 답·까닭을 짧게)."""
    lines = ["# fintech-v1 사람 검토 요약표", "",
             f"- 초안 {counts['items']}문항 중 사람이 볼 {len(rows)}문항. "
             "나머지는 사실표 검산을 통과해 자동으로 남김.",
             "- 판정: 유지 · 고침(고칠 문장) · 버림", "",
             "| # | id | 유형 | 질문 | 기대 답 | 왜 보나 | 판정 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        why = r["왜 사람이 보나"].split(":")[0]
        lines.append(f"| {r['번호']} | {r['id']} | {r['유형']} | "
                     f"{short(r['질문'], 40)} | {short(r['기대 답'], 50)} | "
                     f"{short(why, 14)} | {r['판정']} |")
    path.write_text("\n".join(lines) + "\n", "utf-8")


def save_candidates(checked) -> None:
    path = REVIEW_DIR / f"{NAME}-candidates.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in checked:
            cand = c.cand
            row = {"id": cand.task.id, "type": cand.task.type,
                   "style": cand.task.style, "keys": list(cand.task.keys),
                   "hint": cand.task.hint, "question": cand.question,
                   "answer": cand.answer, "problem": cand.problem,
                   "detail": cand.detail, "flags": c.flags}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_checks(checked) -> None:
    cands = [c.cand for c in checked]
    passed = sum(not c.problem for c in cands)
    reasons = ", ".join(f"{k} {v}" for k, v in tally(cands).items())
    print(f"[③ 검산] 통과 {passed} / {len(cands)}, 탈락 {reasons}")
    for c in cands:
        if c.problem:
            print(f"  {c.task.id} {c.task.type:<5} {c.problem:<12} "
                  f"{c.question[:28]} {c.detail}".rstrip())


def main() -> None:
    sheet = sheet_path()
    docs = {d.id: d for d in read_folder(FIN_DIR)}
    fin_docs, fact_list, data = load_fin_facts(FACTS_FILE)
    facts = {f["key"]: f for f in fact_list}
    tasks = sample_tasks(docs, fact_list, fin_docs, data["no_answer"])
    kinds = Counter(t.type for t in tasks)
    real = sum(t.style == "real" for t in tasks)
    print(f"[① 사실 뽑기] 일 {len(tasks)}개("
          + ", ".join(f"{k} {kinds[k]}" for k in PLAN)
          + f"), 실제 말투 {real}개, 시드 {SEED}")
    llm = cached_gemini(SYNTH_CACHE, synth_gemini(), compact=True)
    with friendly_errors():
        cands = synthesize(llm, tasks, docs, facts, fin_docs)
        print(f"[② 합성] {SYNTH_MODEL} {len(cands)}회")
        checked = [check(c, docs, facts, data["no_answer"])
                   for c in cands]
        duplicate_filter(llm, [c.cand for c in checked if c.item], [])
    for c in checked:
        if c.cand.problem:
            c.item = None
    print_checks(checked)
    print(f"  (③ 중복은 4장과 같은 코사인 {DUPLICATE_COS} 이상, '너무 "
          "쉬움'은 표 근거에 쓰지 않음)")
    chosen, reserve = select(checked)
    items = [c.item for c in chosen]
    kinds = Counter(i.tags["type"] for i in items)
    print(f"[④ 고르기] {len(items)}문항("
          + ", ".join(f"{k} {kinds[k]}" for k in QUOTA)
          + f"), 실제 말투 {sum(i.tags['style'] == 'real' for i in items)}"
          f", 예비 {len(reserve)}")
    for tag, key in (("표 근거", "table"), ("조항 번호", "article"),
                     ("다중 홉", "hops")):
        print(f"  태그 {tag}: {sum(bool(i.tags.get(key)) for i in items)}")
    rows = sheet_rows(chosen)
    meta = {"status": "draft", "created": date.today().isoformat(),
            "synth_model": SYNTH_MODEL, "prompt_hash": prompt_hash(),
            "files_hash": files_hash(FIN_DIR, FACTS_FILE), "seed": SEED,
            "candidates": len(cands), "passed": sum(bool(c.item)
                                                    for c in checked),
            "review_targets": [r["id"] for r in rows], "reviewer": None}
    path = write_evalset(f"{NAME}-draft", items, meta)
    save_items(REVIEW_DIR / f"{NAME}-reserve.jsonl",
               [c.item for c in reserve])
    save_candidates(checked)
    write_sheet(rows, sheet)
    counts = json.loads(path.with_suffix(".meta.json").read_text(
        "utf-8"))["counts"]
    summary = sheet.with_name(sheet.stem.replace("review", "summary")
                              + ".md")
    write_summary(rows, counts, summary)
    why = Counter(f.split(":")[0] for r in rows
                  for f in r["왜 사람이 보나"].split(" / "))
    print(f"[⑤ 사람 검토] {len(rows)}문항(" + ", ".join(
        f"{k} {v}" for k, v in why.items()) + ")")
    print(f"[저장] {path}, {sheet}(.md), {summary}")
    print_cost(llm)


if __name__ == "__main__":
    main()
