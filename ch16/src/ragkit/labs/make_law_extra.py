"""law-v1 다중 홉 2차 후보('추가' 묶음)를 만든다(14장, 1차 검토 뒤).

uv run python -m ragkit.labs.make_law_extra

1차 검토에서 다중 홉 대부분이 한 조문으로 풀렸다(labs.law_review_stats).
그래서 다중 홉만 다시 만든다. 시작 조문은 1차에서 쓰지 않은 조문 먼저,
짝은 여전히 LLM이 목차를 보고 고르고(정규식 그래프를 쓰지 않음), 쓰기
프롬프트는 답의 핵심 요소가 두 조문에 나뉘어 있어야 한다고 못 박고
조문마다 '없으면 답에서 빠지는 것'을 적게 한다. 거르기는 1차와 같고
(중복은 1차 문항과도 견줌), 그 설명이 빠진 후보도 거른다.

만드는 파일(evalsets/review/):
  law-v1-extra.jsonl               추가 묶음(최대 30)
  law-v1-extra-candidates.jsonl    2차 후보 전부와 탈락 이유
  law-v1-review.csv·.md·summary   1차 판정은 그대로 두고 '추가' 줄을
                                   판정 빈칸으로 붙여 다시 쓴다
합성 응답은 cache/ch14-synth2.jsonl에서 재생된다(키 없이 같은 결과).
"""

import json
from collections import Counter

from ragkit.config import SYNTH_MODEL
from ragkit.eval.evalset import read_items, save_items
from ragkit.eval.filters import duplicate_filter, tally
from ragkit.eval.law_set import (
    EXTRA_TASKS, extra_tasks, rule_check, sample_tasks, select_extra,
    synthesize_split, to_item,
)
from ragkit.eval.review_sheet import read_review
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.fintech import costs
from ragkit.labs.make_evalset import synth_gemini
from ragkit.labs.make_law_evalset import (
    COLUMNS, EMBED_CACHE, NAME, REVIEW_DIR, SHEET, sheet_rows,
    write_sheet, write_summary,
)
from ragkit.law import read_laws

SYNTH_CACHE = "ch14-synth2"
EXTRA = REVIEW_DIR / f"{NAME}-extra.jsonl"
GROUP = "추가"


def first_questions(rows: list[dict]) -> list[str]:
    """1차 시트의 질문(고친 질문 포함). 2차 중복 거르기의 비교 대상."""
    found = [r["질문"] for r in rows]
    found += [r["고친 질문"] for r in rows if r["고친 질문"].strip()]
    return found


def merge(old: list[dict], new: list[dict]) -> list[dict]:
    """1차 줄은 그대로, 추가 줄은 새로. 이미 판정한 추가 줄은 판정·
    고친 칸을 옮겨 둔다(다시 돌려도 판정이 지워지지 않게)."""
    first = [r for r in old if r["묶음"] != GROUP]
    judged = {r["id"]: r for r in old if r["묶음"] == GROUP}
    keep = ("판정", "메모", "고친 질문", "고친 기대 답", "고친 유형",
            "고친 근거")
    for row in new:
        before = judged.get(row["id"])
        if before:
            row.update({k: before.get(k, "") for k in keep})
    return [{k: r.get(k, "") for k in COLUMNS} for r in first + new]


def save_candidates(cands) -> None:
    path = REVIEW_DIR / f"{NAME}-extra-candidates.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            row = {"id": c.task.id, "style": c.task.style,
                   "seed": c.task.seed, "partners": c.partners,
                   "why": c.why, "question": c.question,
                   "answer": c.answer, "articles": c.articles(),
                   "parts": c.parts, "problem": c.problem,
                   "detail": c.detail}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    _, articles = read_laws()
    docs = {d.id: d for d in articles}
    tasks = extra_tasks(articles, sample_tasks(articles))
    sheet = read_review(SHEET)
    first = [r for r in sheet if r["묶음"] != GROUP]  # 1차 줄만
    fresh = sum(t.seed not in {r["시작 조문"] for r in first}
                for t in tasks)
    print(f"[① 시작 조문] 다중 홉 2차 {len(tasks)}개(목표 {EXTRA_TASKS}), "
          f"1차 시트에 없던 조문 {fresh}개, 실제 말투 "
          f"{sum(t.style == 'real' for t in tasks)}")
    log = costs()
    llm = cached_gemini(SYNTH_CACHE, synth_gemini(), log)
    embed = cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)
    with friendly_errors():
        cands = synthesize_split(llm, tasks, docs)
        print(f"[② 합성] {SYNTH_MODEL} 최대 {2 * len(tasks)}회(짝 고르기 "
              "+ 나뉨을 적는 쓰기)")
        for c in cands:
            rule_check(c)
        duplicate_filter(embed, cands, first_questions(first))
    passed = [to_item(c) for c in cands if not c.problem]
    reasons = ", ".join(f"{k} {v}" for k, v in tally(cands).items())
    print(f"[④ 거르기] 통과 {len(passed)} / {len(cands)}, 탈락 {reasons}")
    extra = select_extra(passed, docs)
    deleg = sum(i.tags["delegation"] for i in extra)
    print(f"[⑤ 추가 묶음] {len(extra)}문항(위임 {deleg}, 같은 법 "
          f"{len(extra) - deleg}), 실제 말투 "
          f"{sum(i.tags['style'] == 'real' for i in extra)}")
    save_items(EXTRA, extra)
    save_candidates(cands)
    why = {c.task.id: c.why for c in cands}
    new = sheet_rows([(GROUP, extra)], docs, why, start=len(first) + 1)
    rows = merge(sheet, new)
    write_sheet(rows, SHEET)
    summary = SHEET.with_name(f"{NAME}-summary.md")
    write_summary(rows, summary)
    groups = Counter(r["묶음"] for r in rows)
    judged = sum(bool(r["판정"].strip()) for r in rows)
    print(f"[시트] {SHEET}(.md): " + ", ".join(
        f"{k} {v}" for k, v in groups.items())
        + f", 판정 있음 {judged}(1차 판정 보존)")
    print(f"[저장] {EXTRA}, {summary}")
    print_cost(llm)


def load_extra() -> list:
    """추가 묶음(없으면 빈 목록)."""
    return read_items(EXTRA) if EXTRA.exists() else []


if __name__ == "__main__":
    main()
