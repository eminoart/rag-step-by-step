"""'최신 버전만 검색' 메타데이터 필터 한 칸(7장, ④ → ⑤).

uv run python -m ragkit.labs.latest_only

같은 문서 번호(PDS-02 등)의 이전 버전을 검색에서 뺀다. 버전·시행일은
parse.py가 문서 머리에서 읽어 청크 메타데이터에 붙여 두었다.
개정 충돌 문항에서 옛 값이 답에 섞이는지, 옛 값이 어디서 왔는지 본다.
"""

from ragkit.chunk import cite_label
from ragkit.eval.fintech_set import load_fin_facts
from ragkit.facts import contains
from ragkit.labs.fintech import (
    FACTS_FILE, LATEST, STRUCTURE, answer_rate, answer_run, cited, costs,
    grade_run, judge, open_fintech, paired, print_cost, search_run,
    tagged,
)


def main() -> None:
    items, meta = open_fintech()
    fin_docs, facts, data = load_fin_facts(FACTS_FILE)
    old_value = {f["key"]: f["value"] for f in facts
                 if f.get("status") == "superseded"}
    old_docs = {d for d, info in fin_docs.items()
                if info.get("status") == "superseded"}
    stale = next(t["docs"] for t in data["trap"]
                 if t["id"] == "trap-stale-faq")
    ids = tagged(items, "개정 충돌")
    log = costs()
    jg = judge(log)
    print(f"[평가 세트] {meta['name']}, 개정 충돌 {len(ids)}문항")
    print(f"[이전 버전 문서] {', '.join(sorted(old_docs))} / 옛 값이 남은 "
          f"FAQ {', '.join(stale)}")
    runs = []
    for recipe in (STRUCTURE, LATEST):
        run = search_run(recipe, items, log)
        answer_run(run)
        grade_run(jg, run)
        runs.append(run)
        print(f"[{recipe.name}] 검색 청크 {len(run.chunks)}개")
    print("| 칸 | 정답성(개정 충돌) | 옛 값이 든 답 | 상위 5에 이전 버전 | "
          "상위 5에 옛 FAQ | 정답성(전체) |")
    print("|---|---|---|---|---|---|")
    for run in runs:
        rows = [r for r in run.rows if r.item.id in ids]
        stale_answer = [r for r in rows if has_old(r, old_value)]
        top_old = sum(any(h.chunk.doc_id in old_docs for h in run.hits(
            r.item)) for r in rows)
        top_faq = sum(any(h.chunk.doc_id in stale for h in run.hits(
            r.item)) for r in rows)
        print(f"| {run.recipe.name} | "
              f"{answer_rate(run.grades, 'correct', ids)} | "
              f"{len(stale_answer)}/{len(rows)} | {top_old}/{len(rows)} | "
              f"{top_faq}/{len(rows)} | "
              f"{answer_rate(run.grades, 'correct')} |")
    print(f"[④ 대비 ⑤ 짝 차이] 정답성(개정 충돌) "
          f"{paired(runs[0], runs[1], 'correct', ids)}, 정답성(전체) "
          f"{paired(runs[0], runs[1], 'correct')}")
    citations(runs[1], ids)
    leftovers(runs[1], ids, old_value, stale)
    print_cost(log)


def has_old(row, old_value: dict) -> bool:
    """답에 그 문항의 옛 값이 들어 있나(지금 값과 같은 글자면 셈 안 함)."""
    now = [e.value for e in row.item.evidence]
    return any(contains(row.text, old_value[k])
               and not any(contains(old_value[k], v) for v in now)
               for k in row.item.outdated)


def citations(run, ids: set[str]) -> None:
    """답 인용에 메타데이터 붙이기: 문서 번호 · 버전 · 조항·표 · 쪽."""
    row = next(r for r in run.rows if r.item.id in ids and not r.refused)
    print(f"[인용 이름] {row.item.id} {row.item.question}")
    for n, hit in cited(run, row):
        print(f"  [{n}] {cite_label(hit.chunk)}")


def leftovers(run, ids: set[str], old_value: dict, stale: list) -> None:
    """필터 뒤에도 옛 값이 남은 문항과, 그 값이 든 청크의 문서."""
    print(f"[필터 뒤에도 옛 값] {run.recipe.name}")
    found = False
    for row in run.rows:
        if row.item.id not in ids or not has_old(row, old_value):
            continue
        found = True
        olds = [old_value[k] for k in row.item.outdated]
        source = sorted({h.chunk.doc_id for h in run.hits(row.item)
                         if any(contains(h.chunk.text, v) for v in olds)})
        kind = "옛 FAQ" if set(source) & set(stale) else "기타"
        print(f"  {row.item.id} 옛 값 {', '.join(olds)} ← "
              f"{', '.join(source) or '청크에 없음'}({kind})")
        print(f"    답: {row.text[:70]}")
    if not found:
        print("  없음")


if __name__ == "__main__":
    main()
