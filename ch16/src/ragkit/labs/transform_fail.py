"""10장 실패 사례: HyDE 가짜 답이 1위를 망친 문항, 그리고 9장의 공지 문항.

uv run python -m ragkit.labs.transform_fail

1) HyDE가 1위를 망친 문항(벡터 검색 1위는 정답 근거, HyDE 1위는 아님)마다
   가짜 답, 바뀐 1위 문서, 가짜 답과 그 청크에 함께 든 숫자를 찍는다.
   바뀐 1위가 정답과 다른 상품이고 숫자가 겹치면 [숫자 → 다른 상품].
2) 9장 리랭커 A가 상품설명서 대신 공지·금리표·FAQ·특약을 1위로 올린
   9문항이 컨텍스트 검색 뒤 어떻게 됐는지(1위 문서와 정답 문서 순위).
3) 공지·금리표·FAQ가 1위인데 정답 근거는 아닌 문항 수(벡터 → 문맥)와
   컨텍스트 검색이 1위 맞음·틀림을 바꾼 문항.
"""

import re

from ragkit.labs.fintech import costs, metric_values, print_cost
from ragkit.labs.keyword import prepare, product_in
from ragkit.labs.transform_runs import (
    build_context, context_cell, query_cell, transform_all,
)

# 9장 rerank_fail이 찍은 '망침' 9문항과 리랭커 A가 1위로 올린 문서
# (code/ch09/_output/04-rerank-fail.txt)
CH09_LOST = {"f005": "faq-01", "f015": "rte-01", "f026": "rte-01",
             "f052": "spc-02", "f097": "ntc-02", "f099": "ntc-01",
             "f100": "ntc-07", "f104": "ntc-01", "f110": "faq-01"}
NOTICE_LIKE = ("ntc-", "rte-", "faq-")  # 공지·금리표·FAQ
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def main() -> None:
    log = costs()
    setup = prepare(log)
    base = setup.dense
    hyde = query_cell(setup, "hyde", transform_all(setup, "hyde", log))
    context = context_cell(setup, build_context(setup, log))
    hyde_failures(setup, base, hyde)
    notice_questions(setup, base, context.run)
    notice_counts(setup, base, context.run)
    context_changes(base, context.run)
    print_cost(log)


def gold_docs(item) -> list[str]:
    return sorted({e.doc_id for e in item.evidence})


def numbers(text: str) -> set[str]:
    """글에 든 숫자(쉼표는 뺌). 한 자리 숫자는 너무 흔해 뺀다."""
    found = {n.replace(",", "") for n in NUMBER.findall(text)}
    return {n for n in found if len(n) > 1}


def hyde_failures(setup, base, hyde) -> None:
    before = metric_values(base, "hit@1")
    after = metric_values(hyde.run, "hit@1")
    titles = base.titles()
    lost = [i for i in setup.items
            if i.id in before and before[i.id] > after[i.id]]
    print(f"[HyDE가 1위를 망친 문항] {len(lost)}개(벡터 검색 1위는 정답 근거)")
    kinds = {KIND_NUMBER: 0, KIND_OTHER: 0, KIND_SAME: 0}
    for item in lost:
        top = hyde.run.ranked[item.id][0].chunk
        fake = hyde.texts[item.id][0]
        shared = sorted(numbers(fake) & numbers(top.text) -
                        numbers(item.question))
        kind = failure_kind(top.doc_id, gold_docs(item), shared)
        kinds[kind] += 1
        print(f"\n[{kind}] {item.id} {item.question}")
        print(f"  정답 {', '.join(gold_docs(item))} → HyDE 1위 "
              f"{top.doc_id} {titles[top.doc_id]}"
              f"{product_note(top.doc_id, item.question, titles)}")
        print(f"  가짜 답: {fake[:120]}{'…' if len(fake) > 120 else ''}")
        for number in shared:
            print(f"  숫자 {number}: 가짜 답에도, 1위 청크의 "
                  f"'{line_with(top.text, number)}'에도 있음")
    print("\n  " + ", ".join(f"{k} {v}" for k, v in kinds.items()))


KIND_NUMBER = "숫자가 겹친 다른 문서"
KIND_OTHER = "다른 문서"
KIND_SAME = "같은 문서의 다른 청크"


def failure_kind(top: str, gold: list[str], shared: list[str]) -> str:
    if top in gold:
        return KIND_SAME
    return KIND_NUMBER if shared else KIND_OTHER


def product_note(top: str, question: str, titles: dict) -> str:
    """1위 문서의 상품이 질문의 상품과 다르거나 질문에 없던 것이면."""
    mine, asked = product_in(titles[top]), product_in(question)
    if mine is None or mine == asked:
        return ""
    if asked is None:
        return f"(질문에 없던 상품: {mine})"
    return f"(질문과 다른 상품: {mine})"


def line_with(text: str, number: str) -> str:
    for line in text.splitlines():
        if number in line.replace(",", ""):
            return line.strip()[:60]
    return ""


def doc_rank(run, item, docs: list[str]) -> str:
    for r, hit in enumerate(run.ranked[item.id], 1):
        if hit.chunk.doc_id in docs:
            return f"{r}위"
    return "10 밖"


def notice_questions(setup, base, context) -> None:
    titles = base.titles()
    print("\n[9장이 넘긴 9문항] 리랭커 A가 상품설명서 대신 공지 등을 "
          "1위로 올린 문항")
    print("| 문항 | 정답 문서 | 벡터 1위 | 문맥 1위 | 정답 순위(벡터 → 문맥) "
          "| A가 올린 문서 순위(벡터 → 문맥) |")
    print("|---|---|---|---|---|---|")
    for item in setup.items:
        if item.id not in CH09_LOST:
            continue
        gold = gold_docs(item)
        old = base.ranked[item.id][0].chunk.doc_id
        new = context.ranked[item.id][0].chunk.doc_id
        rival = [CH09_LOST[item.id]]
        print(f"| {item.id} | {', '.join(gold)} | {old} | {new} | "
              f"{doc_rank(base, item, gold)} → "
              f"{doc_rank(context, item, gold)} | {rival[0]} "
              f"{doc_rank(base, item, rival)} → "
              f"{doc_rank(context, item, rival)} |")
    names = sorted({d for i in setup.items if i.id in CH09_LOST
                    for d in gold_docs(i)} | set(CH09_LOST.values()))
    print("  " + ", ".join(f"{d} {titles[d]}" for d in names))


def notice_counts(setup, base, context) -> None:
    counts = []
    for run in (base, context):
        n = 0
        for item in setup.items:
            gold = gold_docs(item)
            top = run.ranked[item.id][0].chunk.doc_id
            if gold and top not in gold and top.startswith(NOTICE_LIKE):
                n += 1
        counts.append(n)
    print(f"\n[공지·금리표·FAQ가 1위인데 정답 근거가 아닌 문항] "
          f"벡터 검색 {counts[0]} → 컨텍스트 검색 {counts[1]}")


def context_changes(base, context) -> None:
    """컨텍스트 검색이 1위 맞음·틀림을 바꾼 문항(답 있음 문항만)."""
    before = metric_values(base, "hit@1")
    after = metric_values(context, "hit@1")
    fixed = [i for i in before if after[i] > before[i]]
    broke = [i for i in before if after[i] < before[i]]
    print(f"[컨텍스트 검색이 1위를 바꾼 문항] 고침 {len(fixed)}"
          f"({', '.join(fixed)}), 망침 {len(broke)}({', '.join(broke)})")


if __name__ == "__main__":
    main()
