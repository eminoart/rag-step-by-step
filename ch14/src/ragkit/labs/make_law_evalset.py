"""4부 평가 세트 초안 law-v1-draft를 만든다(14장, 4장 절차 재실행).

uv run python -m ragkit.labs.make_law_evalset

① 시작 조문 뽑기(시드 0) → ② gemini-3.8-flash로 후보 합성(다중 홉은
짝 고르기 + 쓰기 두 번) → ③ 인용 위치 → ④ 기계 거르기 + 중복 →
⑤ 고르기(60문항 + 예비)와 사람 검토 시트. 그래프 코드는 쓰지 않는다.
합성 응답은 cache/ch14-synth.jsonl, 중복 거르기 임베딩은 ch14-embed에서
재생된다(키 없이 같은 초안).

만드는 파일(evalsets/):
  law-v1-draft.jsonl·.meta.json   사람 검토 전 초안(본 문항 60)
  review/law-v1-review.csv·.md    검토 시트(본 + 예비, 점검 열 포함)
  review/law-v1-summary.md        한눈에 보는 요약표
  review/law-v1-candidates.jsonl  후보 전부와 탈락 이유
  review/law-v1-reserve.jsonl     예비 문항
검토를 마치면 labs.freeze_law로 law-v1을 동결한다.
"""

import csv
import json
from collections import Counter
from datetime import date

from ragkit.config import SYNTH_MODEL
from ragkit.eval.evalset import EVALSET_DIR, docs_hash, save_items
from ragkit.eval.evalset import write_evalset
from ragkit.eval.filters import DUPLICATE_COS, duplicate_filter, tally
from ragkit.eval.law_set import (
    MULTI, PLAN, QUOTA, SEED, checks, parts_text, prompt_hash, rule_check,
    sample_tasks, select, soft_flags, synthesize, tag_text, to_item,
)
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.fintech import costs
from ragkit.labs.make_evalset import synth_gemini
from ragkit.labs.make_fintech_evalset import filled, short
from ragkit.law import read_laws

NAME = "law-v1"
SYNTH_CACHE = "ch14-synth"
EMBED_CACHE = "ch14-embed"
REVIEW_DIR = EVALSET_DIR / "review"
SHEET = REVIEW_DIR / f"{NAME}-review.csv"
CHECKS = ["근거 id 존재", "근거 조문 수", "조문 번호 지름길",
          "법령 단계 언급", "한 조문 숫자"]
COLUMNS = (["묶음", "번호", "id", "판정", "메모", "태그", "말투", "질문",
            "기대 답", "근거 조문", "근거", "시작 조문", "짝을 고른 까닭",
            "나뉨"]
           + CHECKS + ["왜 사람이 보나", "고친 질문", "고친 기대 답",
                       "고친 유형", "고친 근거"])


def evidence_text(item) -> str:
    if not item.evidence:
        return "없음(답 없음 문항)"
    return "\n".join(f"{e.doc_id} | {' '.join(e.quote.split())}"
                     for e in item.evidence)


def why_review(item, docs) -> str:
    """모든 문항을 사람이 본다. 까닭을 먼저 적어 둔다."""
    flags = soft_flags(item, docs)
    if item.tags["type"] == MULTI:
        flags.append("근거 조문 둘 다 있어야 답이 나오나")
    elif not item.answerable:
        flags.append("정말 세 법령 어디에도 답이 없나")
    else:
        flags.append("이 조문 하나로 답이 끝나나")
    return " / ".join(flags)


def sheet_rows(groups, docs, why: dict, start: int = 1) -> list[dict]:
    """groups: [("본", 문항들), ("예비", 문항들)]. 판정 칸은 비운다."""
    rows = []
    for group, part in groups:
        for item in part:
            row = {"묶음": group, "번호": start + len(rows), "id": item.id,
                   "판정": "", "메모": "", "태그": tag_text(item),
                   "말투": item.tags["style"], "질문": item.question,
                   "기대 답": item.answer,
                   "근거 조문": ", ".join(item.tags["articles"]) or "-",
                   "근거": evidence_text(item),
                   "시작 조문": item.tags["seed"],
                   "짝을 고른 까닭": why.get(item.id, ""),
                   "나뉨": parts_text(item),
                   "왜 사람이 보나": why_review(item, docs),
                   "고친 질문": "", "고친 기대 답": "", "고친 유형": "",
                   "고친 근거": ""}
            rows.append(row | checks(item, docs))
    return rows


def sheet_path():
    done = filled(SHEET)
    if not done:
        return SHEET
    new = SHEET.with_name(f"{NAME}-review-new.csv")
    print(f"[검토 시트] 이미 검토한 시트가 있어(판정 {done}개) 새 빈 "
          f"시트를 {new}(.md)에 씁니다.\n  검토한 {SHEET}는 그대로 둡니다.")
    return new


HOW_TO = [
    "- 판정은 CSV의 판정 칸에 유지·고침·버림 중 하나를 적습니다. 이 md는 "
    "읽기용입니다. 본 문항은 모두 판정해야 동결됩니다.",
    "- 다중 홉은 근거 조문을 원문(data/law-kr/)과 대조해, 둘 다 있어야 답이 "
    "나오는지 봅니다. 한 조문으로 풀리면 고침(유형을 '단일 홉'으로) 또는 "
    "버림. 한 조문씩으로 각각 풀리는 두 질문을 이어 붙인 것도 다중 홉이 "
    "아닙니다.",
    "- 고침이면 고친 질문·고친 기대 답을 채웁니다. 근거를 바꾸려면 고친 "
    "근거에 '조문id | 원문 문장'(한 줄에 하나)을 적습니다. 위치는 코드가 "
    "원문에서 다시 찾습니다.",
    "- 동결(labs.freeze_law): 본 문항 중 유지·고침 + 버린 자리는 같은 "
    "유형 예비(유지·고침)로 채움 + 예비·추가 묶음의 다중 홉 중 유지·고침인 "
    "것 전부를 덧붙임. 판정하지 않은 예비·추가는 쓰지 않습니다.",
    "- 추가 묶음(a001…)은 1차 검토 뒤 다중 홉만 다시 만든 2차 후보입니다. "
    "나뉨 칸에 조문마다 '없으면 답에서 빠지는 것'을 모델이 적었습니다.",
    "- 점검 열: 근거 id 존재(예가 정상), 조문 번호 지름길(질문에 조문 "
    "번호가 있으면 검색이 쉬워짐), 법령 단계 언급(질문에 '시행령' 등), "
    "한 조문 숫자(다중 홉인데 답의 숫자가 모두 한 조문에서 나옴).",
    "- 짝은 LLM이 목차를 보고 고른 것입니다. 참조 그래프(정규식)는 쓰지 "
    "않았습니다(day11 결정 3).",
]


def write_sheet(rows: list[dict], sheet) -> None:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"# {NAME} 검토 시트(본 문항 + 예비 + 추가)", "", *HOW_TO,
             ""]
    for r in rows:
        marks = " · ".join(f"{k} {r[k]}" for k in CHECKS[2:] if r[k])
        lines += [f"## {r['번호']}. [{r['묶음']}] {r['id']} · {r['태그']}"
                  f" · {r['말투']}", "", f"- 질문: {r['질문']}",
                  f"- 기대 답: {r['기대 답']}",
                  f"- 근거 조문: {r['근거 조문']} (시작 {r['시작 조문']})",
                  "- 근거: " + r["근거"].replace("\n", "\n  ")]
        if r["짝을 고른 까닭"]:
            lines.append(f"- 짝을 고른 까닭: {r['짝을 고른 까닭']}")
        if r.get("나뉨"):
            lines.append("- 나뉨: " + r["나뉨"].replace("\n", "\n  "))
        lines += [f"- 점검: 근거 id 존재 {r['근거 id 존재']}"
                  + (f" · {marks}" if marks else ""),
                  f"- 왜 사람이 보나: {r['왜 사람이 보나']}"]
        lines += verdict_lines(r) + [""]
    sheet.with_suffix(".md").write_text("\n".join(lines) + "\n", "utf-8")


def verdict_lines(r: dict) -> list[str]:
    """판정이 있으면 그대로(1차 판정 보존), 없으면 빈 칸."""
    if not r["판정"].strip():
        return ["- 판정: [ ] 유지  [ ] 고침  [ ] 버림"]
    lines = [f"- 판정: **{r['판정']}**"
             + (f" — {r['메모']}" if r["메모"].strip() else "")]
    for key in ("고친 유형", "고친 질문", "고친 기대 답", "고친 근거"):
        if r.get(key, "").strip():
            lines.append(f"  - {key}: " + r[key].replace("\n", " / "))
    return lines


def write_summary(rows: list[dict], path) -> None:
    lines = [f"# {NAME} 사람 검토 요약표", "",
             f"- 본 {sum(r['묶음'] == '본' for r in rows)}문항 + 예비 "
             f"{sum(r['묶음'] == '예비' for r in rows)}문항 + 추가 "
             f"{sum(r['묶음'] == '추가' for r in rows)}문항. 모두 사람이 "
             "봅니다.", "- 판정: 유지 · 고침(고칠 문장) · 버림", "",
             "| # | 묶음 | id | 태그 | 근거 조문 | 질문 | 기대 답 | 점검 "
             "| 판정 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        marks = "·".join(k for k in CHECKS[2:] if r[k]) or "-"
        lines.append(f"| {r['번호']} | {r['묶음']} | {r['id']} | "
                     f"{r['태그']} | {r['근거 조문']} | "
                     f"{short(r['질문'], 40)} | {short(r['기대 답'], 50)} "
                     f"| {marks} | {r['판정']} |")
    path.write_text("\n".join(lines) + "\n", "utf-8")


def save_candidates(cands) -> None:
    path = REVIEW_DIR / f"{NAME}-candidates.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            t = c.task
            row = {"id": t.id, "type": t.type, "style": t.style,
                   "seed": t.seed, "partners": c.partners, "why": c.why,
                   "question": c.question, "answer": c.answer,
                   "articles": c.articles(), "problem": c.problem,
                   "detail": c.detail}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def print_plan(tasks) -> None:
    kinds = Counter(t.type for t in tasks)
    real = sum(t.style == "real" for t in tasks)
    parts = []
    for kind, shares in PLAN.items():
        levels = "·".join(f"{k} {v}" for k, v in shares.items())
        parts.append(f"{kind} {kinds[kind]}({levels})")
    print(f"[① 시작 조문] 일 {len(tasks)}개: " + ", ".join(parts)
          + f", 실제 말투 {real}개, 시드 {SEED}")


def print_selected(items, reserve) -> None:
    kinds = Counter(i.tags["type"] for i in items)
    spread = ", ".join(f"{k} {kinds[k]}" for k in QUOTA)
    multi = [i for i in items if i.tags["type"] == MULTI]
    deleg = sum(i.tags["delegation"] for i in items)
    print(f"[⑤ 고르기] {len(items)}문항({spread}), 그중 위임 {deleg}"
          f"(다중 홉 {sum(i.tags['delegation'] for i in multi)}), "
          f"실제 말투 {sum(i.tags['style'] == 'real' for i in items)}, "
          f"예비 {len(reserve)}")


def print_marks(rows) -> None:
    for group in ("본", "예비"):
        mine = [r for r in rows if r["묶음"] == group]
        marks = {k: sum(bool(r[k]) for r in mine) for k in CHECKS[2:]}
        bad_id = sum(r["근거 id 존재"] != "예" and r["근거 조문"] != "-"
                     for r in mine)
        print(f"[점검 열·{group} {len(mine)}] 근거 id 없음 {bad_id}, "
              + ", ".join(f"{k} {v}" for k, v in marks.items()))


def main() -> None:
    sheet = sheet_path()
    _, articles = read_laws()
    docs = {d.id: d for d in articles}
    tasks = sample_tasks(articles)
    print_plan(tasks)
    log = costs()
    llm = cached_gemini(SYNTH_CACHE, synth_gemini(), log)
    embed = cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)
    with friendly_errors():
        cands = synthesize(llm, tasks, docs)
        calls = len(tasks) + sum(t.type == MULTI for t in tasks)
        print(f"[② 합성] {SYNTH_MODEL} 최대 {calls}회(다중 홉은 짝 "
              f"고르기 + 쓰기), 인용 {sum(len(c.evidence) for c in cands)}"
              "개를 원문에서 찾음")
        for c in cands:
            rule_check(c)
        duplicate_filter(embed, cands, [])
    passed = sum(not c.problem for c in cands)
    reasons = ", ".join(f"{k} {v}" for k, v in tally(cands).items())
    print(f"[④ 거르기] 통과 {passed} / {len(cands)}, 탈락 {reasons}")
    print(f"  (너무 쉬움·숫자·중복 코사인 {DUPLICATE_COS}은 4장과 같은 "
          "기준)")
    alive = [to_item(c) for c in cands if not c.problem]
    by_type = Counter(i.tags["type"] for i in alive)
    print("  통과 유형별: " + ", ".join(f"{k} {by_type[k]}"
                                        for k in QUOTA))
    items, reserve = select(alive, docs)
    print_selected(items, reserve)
    why = {c.task.id: c.why for c in cands}
    rows = sheet_rows([("본", items), ("예비", reserve)], docs, why)
    meta = {"status": "draft", "created": date.today().isoformat(),
            "synth_model": SYNTH_MODEL, "prompt_hash": prompt_hash(),
            "docs_hash": docs_hash(articles), "seed": SEED,
            "candidates": len(cands), "passed": passed,
            "reserve": [i.id for i in reserve], "reviewer": None}
    path = write_evalset(f"{NAME}-draft", items, meta)
    save_items(REVIEW_DIR / f"{NAME}-reserve.jsonl", reserve)
    save_candidates(cands)
    write_sheet(rows, sheet)
    summary = sheet.with_name(sheet.stem.replace("review", "summary")
                              + ".md")
    write_summary(rows, summary)
    print_marks(rows)
    print(f"[저장] {path}, {sheet}(.md), {summary}")
    print_cost(llm)


if __name__ == "__main__":
    main()
