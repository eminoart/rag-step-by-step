"""3부 평가 세트 초안 techdocs-v1-draft를 만든다(12장, 4장 절차 재실행).

uv run python -m ragkit.labs.make_techdocs_evalset

① 구간 뽑기(시드 0) → ② gemini-3.8-flash로 후보 222개 합성 →
③ 인용 위치 → ④ 규칙 필터(판 확인 포함) + 중복 → ⑤ 고르기(100문항)
와 사람 검토 시트(기계가 못 거르는 문항만). 합성 응답은
cache/ch12-synth.jsonl, 중복 거르기 임베딩은 ch12-embed에서 재생된다.

만드는 파일(evalsets/):
  techdocs-v1-draft.jsonl·.meta.json   사람 검토 전 초안
  review/techdocs-v1-review.csv·.md    검토 시트(7장과 같은 형식)
  review/techdocs-v1-summary.md        작가가 채팅에서 볼 요약 표
  review/techdocs-v1-candidates.jsonl  후보 전부와 탈락 이유
  review/techdocs-v1-reserve.jsonl     예비 문항
검토를 마치면 labs.freeze_techdocs로 techdocs-v1을 동결한다.
"""

import csv
import json
import random
from collections import Counter
from datetime import date

from ragkit.config import SYNTH_MODEL
from ragkit.eval.evalset import docs_hash, save_items, write_evalset
from ragkit.eval.filters import DUPLICATE_COS, duplicate_filter, tally
from ragkit.eval.techdocs_set import (
    PLAN, QUOTA, SEED, group_of, prompt_hash, review_flags, rule_check,
    sample_tasks, select, synthesize, to_item,
)
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.fintech import costs
from ragkit.labs.make_evalset import synth_gemini
from ragkit.labs.make_fintech_evalset import (
    COLUMNS, REVIEW_DIR, filled, short,
)
from ragkit.labs.techdocs import NAME, embed_llm, read_docs, version_of

SYNTH_CACHE = "ch12-synth"
SHEET = REVIEW_DIR / f"{NAME}-review.csv"


def evidence_text(item) -> str:
    if not item.evidence:
        return "없음(답 없음 문항)"
    return "\n".join(f"{e.doc_id}: {' '.join(e.quote.split())}"
                     for e in item.evidence)


def sheet_rows(items, docs) -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    for item in items:
        flags = review_flags(item, docs, rng)
        if not flags:
            continue
        rows.append({
            "번호": len(rows) + 1, "id": item.id, "판정": "", "메모": "",
            "유형": item.tags["type"], "태그": item.tags["version"] or "-",
            "말투": item.tags["style"], "질문": item.question,
            "기대 답": item.answer, "근거": evidence_text(item),
            "왜 사람이 보나": " / ".join(flags), "고친 질문": "",
            "고친 기대 답": "", "고친 유형": "", "고친 태그": "",
            "고친 근거": ""})
    return rows


def sheet_path():
    done = filled(SHEET)
    if not done:
        return SHEET
    new = SHEET.with_name(f"{NAME}-review-new.csv")
    print(f"[검토 시트] 이미 검토한 시트가 있어(판정 {done}개) 새 빈 "
          f"시트를 {new}(.md)에 씁니다.\n  검토한 {SHEET}는 그대로 둡니다.")
    return new


def write_sheet(rows: list[dict], sheet) -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"# {NAME} 검토 시트(기계가 못 거르는 문항만)", "",
             "- 판정은 CSV의 판정 칸에 유지·고침·버림 중 하나를 적습니다. "
             "이 md는 읽기용입니다.",
             "- 고침이면 고친 질문·고친 기대 답 칸을 채웁니다. 근거를 "
             "바꾸려면 고친 근거에 '문서id: 원문 문장'(한 줄에 하나)을 "
             "적습니다. 위치는 코드가 원문에서 다시 찾습니다.",
             "- 답 없음 문항에 문서 답이 있으면 고침으로 적고 고친 유형"
             "(사실·절차)과 고친 근거를 채웁니다.",
             "- 태그 칸은 버전 지정 판(v1.35·v1.36)입니다. 판 문서는 "
             "data/k8s-ko/<판>/<경로>.md에 있습니다.",
             "- 여기 없는 문항은 기계 검사를 통과해 자동으로 남깁니다. "
             "버린 자리는 예비로 채우지 않습니다.", ""]
    for r in rows:
        lines += [f"## {r['번호']}. {r['id']} · {r['유형']} · {r['태그']} "
                  f"· {r['말투']}", "", f"- 질문: {r['질문']}",
                  f"- 기대 답: {r['기대 답']}",
                  "- 근거: " + r["근거"].replace("\n", "\n  "),
                  f"- 왜 사람이 보나: {r['왜 사람이 보나']}",
                  "- 판정: [ ] 유지  [ ] 고침  [ ] 버림", ""]
    sheet.with_suffix(".md").write_text("\n".join(lines) + "\n", "utf-8")


def write_summary(rows: list[dict], total: int, path) -> None:
    """작가가 채팅에서 한눈에 볼 표(7장과 같은 모양)."""
    lines = [f"# {NAME} 사람 검토 요약표", "",
             f"- 초안 {total}문항 중 사람이 볼 {len(rows)}문항. "
             "나머지는 기계 검사를 통과해 자동으로 남김.",
             "- 판정: 유지 · 고침(고칠 문장) · 버림", "",
             "| # | id | 유형 | 판 | 질문 | 기대 답 | 왜 보나 | 판정 |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        why = r["왜 사람이 보나"].split(":")[0]
        lines.append(f"| {r['번호']} | {r['id']} | {r['유형']} | "
                     f"{r['태그']} | {short(r['질문'], 40)} | "
                     f"{short(r['기대 답'], 50)} | {short(why, 14)} | "
                     f"{r['판정']} |")
    path.write_text("\n".join(lines) + "\n", "utf-8")


def save_candidates(cands) -> None:
    path = REVIEW_DIR / f"{NAME}-candidates.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            t = c.task
            row = {"id": t.id, "type": t.type, "version": t.version,
                   "style": t.style, "doc_id": t.doc_id,
                   "question": c.question, "answer": c.answer,
                   "problem": c.problem, "detail": c.detail}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_checks(cands) -> None:
    passed = sum(not c.problem for c in cands)
    reasons = ", ".join(f"{k} {v}" for k, v in tally(cands).items())
    print(f"[④ 필터] 통과 {passed} / {len(cands)}, 탈락 {reasons}")


def main() -> None:
    sheet = sheet_path()
    docs = {d.id: d for d in read_docs()}
    tasks = sample_tasks(docs)
    plan = Counter(t.version and f"버전 {t.version}" or t.type
                   for t in tasks)
    real = sum(t.style == "real" for t in tasks)
    print(f"[① 구간] 일 {len(tasks)}개(" + ", ".join(
        f"{k} {plan[k]}" for k in PLAN) + f"), 실제 말투 {real}개, "
        f"시드 {SEED}")
    log = costs()
    llm = cached_gemini(SYNTH_CACHE, synth_gemini(), log)
    with friendly_errors():
        cands = synthesize(llm, tasks, docs)
        found = sum(len(c.evidence) for c in cands)
        print(f"[②·③ 합성] {SYNTH_MODEL} {len(cands)}회, 인용 "
              f"{found}개를 원문에서 찾음")
        for c in cands:
            rule_check(c, version_of)
        duplicate_filter(embed_llm(log), cands, [])
    print_checks(cands)
    print(f"  (② 너무 쉬움·④ 숫자·③ 중복 코사인 {DUPLICATE_COS}은 "
          "4장과 같은 기준)")
    items, reserve = select([to_item(c) for c in cands if not c.problem])
    groups = Counter(group_of(i) for i in items)
    print(f"[⑤ 고르기] {len(items)}문항(" + ", ".join(
        f"{k} {groups[k]}" for k in QUOTA) + "), 답 있음 "
        f"{sum(i.answerable for i in items)}, 실제 말투 "
        f"{sum(i.tags['style'] == 'real' for i in items)}, 예비 "
        f"{len(reserve)}")
    rows = sheet_rows(items, docs)
    meta = {"status": "draft", "created": date.today().isoformat(),
            "synth_model": SYNTH_MODEL, "prompt_hash": prompt_hash(),
            "docs_hash": docs_hash(list(docs.values())), "seed": SEED,
            "candidates": len(cands),
            "passed": sum(not c.problem for c in cands),
            "review_targets": [r["id"] for r in rows], "reviewer": None}
    path = write_evalset(f"{NAME}-draft", items, meta)
    save_items(REVIEW_DIR / f"{NAME}-reserve.jsonl", reserve)
    save_candidates(cands)
    write_sheet(rows, sheet)
    summary = sheet.with_name(sheet.stem.replace("review", "summary")
                              + ".md")
    write_summary(rows, len(items), summary)
    why = Counter(f.split(":")[0] for r in rows
                  for f in r["왜 사람이 보나"].split(" / "))
    print(f"[⑤ 사람 검토] {len(rows)}문항(" + ", ".join(
        f"{k} {v}" for k, v in why.items()) + ")")
    print(f"[저장] {path}, {sheet}(.md), {summary}")
    print_cost(llm)


if __name__ == "__main__":
    main()
