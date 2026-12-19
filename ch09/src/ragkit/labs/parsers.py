"""PDF 추출 세 방법을 같은 평가 세트로 잰다(7장).

uv run python -m ragkit.labs.parsers

세 칸은 PDF 읽는 법만 다르다(HTML 칸 나누기·잡음 지우기·행 문장·
청크 500/100은 같음). 검색은 답 있는 문항 전부와 표 근거 문항,
정답성은 표 근거 문항만 잰다. 판정이 갈린 문항은 답에 기대 값·이전 버전
값이 있는지, 넣은 청크에 기대 값이 있는지를 함께 찍는다(원인 나누기).
끝에 실패 장면 질문 하나를 칸마다.
"""

import textwrap
from dataclasses import replace

from ragkit.eval.fintech_set import load_fin_facts
from ragkit.facts import contains, numbers_with_unit
from ragkit.labs.fintech import (
    FACTS_FILE, PARSED, Recipe, answer_rate, answer_run, ask, chunk_stats,
    costs, grade_run, judge, mean_ci, metric_values, open_fintech,
    print_cost, search_run, tagged,
)
from ragkit.labs.pdf_text import MARK
from ragkit.parse import ReadConfig

RECIPES = (
    Recipe("pypdf 기본", ReadConfig("basic")),
    Recipe("pypdf layout", ReadConfig("layout")),
    replace(PARSED, name="pdfplumber 표"),
)
QUESTION = "정기예금 6개월짜리 기본금리 몇 프로예요?"
EXPECT = "연 2.85%"  # rte-01·pds-02(정기예금 플러스 6개월은 연 3.05%)


def main() -> None:
    items, meta = open_fintech()
    log = costs()
    jg = judge(log)
    table = tagged(items, "표 근거")
    print(f"[평가 세트] {meta['name']}({meta['status']}), 표 근거 "
          f"{len(table)}문항")
    print("| PDF 읽기 | 청크 | Recall@5(전체) | Recall@5(표 근거) | "
          "MRR@10(표 근거) | 정답성(표 근거) |")
    print("|---|---|---|---|---|---|")
    runs = []
    for recipe in RECIPES:
        run = search_run(recipe, items, log)
        answer_run(run, only=table)
        grade_run(jg, run, faith=False)
        runs.append(run)
        r_all = list(metric_values(run, "recall@5").values())
        r_tab = list(metric_values(run, "recall@5", table).values())
        mrr = list(metric_values(run, "mrr@10", table).values())
        print(f"| {recipe.name} | {chunk_stats(run)} | {mean_ci(r_all)} | "
              f"{mean_ci(r_tab)} | {mean_ci(mrr)} | "
              f"{answer_rate(run.grades, 'correct')} |")
    differ(runs, table)
    print(f"[실패 장면] '{QUESTION}' (정답 {EXPECT})")
    for run in runs:
        scene(run)
    print_cost(log)


def differ(runs, ids: set[str]) -> None:
    """세 칸의 정답성 판정이 갈린 표 근거 문항: 칸마다 판정·값·답."""
    facts = {f["key"]: f for f in load_fin_facts(FACTS_FILE)[1]}
    verdicts = [{g.id: g.verdict or "거절" for g in run.grades}
                for run in runs]
    split = [i for i in sorted(ids) if len({v[i] for v in verdicts}) > 1]
    print(f"[판정이 갈린 문항] {len(split)}개")
    print("  (답: 그 값의 숫자가 답에 모두 있나 · 청크: 상위 5에 같은 문서 + "
          "그 값, Recall@5 규칙)")
    for i in split:
        item = next(r.item for r in runs[0].rows if r.item.id == i)
        e = item.evidence[0]
        olds = [facts[k] for k in item.outdated]
        print(f"  {i} {item.question}")
        print(f"    기대 {e.value}({e.doc_id})" + "".join(
            f" · 이전 버전 값 {f['value']}({f['doc_id']})" for f in olds))
        for run, v in zip(runs, verdicts):
            row = next(r for r in run.rows if r.item.id == i)
            print(f"    {run.recipe.name}: {v[i]} | "
                  f"{value_marks(row.text, e.value, olds)} | "
                  f"청크: {in_chunks(run, item)}")
            print(wrapped(row.text))


def has_numbers(text: str, value: str) -> bool:
    """값의 숫자(단위 한 글자 포함)가 글에 모두 있나. '50만 원~500만 원'과
    '50만 원부터 500만 원까지'를 같게 본다."""
    return numbers_with_unit(value) <= numbers_with_unit(text)


def value_marks(answer: str, value: str, olds: list[dict]) -> str:
    mark = "있음" if has_numbers(answer, value) else "없음"
    text = f"답: 기대 값 {mark}"
    if olds:
        old = any(has_numbers(answer, f["value"]) for f in olds)
        text += f", 옛 값 {'있음' if old else '없음'}"
    return text


def in_chunks(run, item) -> str:
    e = item.evidence[0]
    found = any(h.chunk.doc_id == e.doc_id and contains(h.chunk.text,
                                                        e.value)
                for h in run.hits(item))
    return "기대 값 있음" if found else "기대 값 없음"


def wrapped(answer: str) -> str:
    """답 전체를 줄 바꿔 찍는다. 아주 길면 줄임 표시(…)를 붙인다."""
    short = textwrap.shorten(answer, 240, placeholder=" …")
    return textwrap.fill(short, 64, initial_indent=" " * 6,
                         subsequent_indent=" " * 6)


def scene(run) -> None:
    """실패 장면 질문 하나: 답과 rte-01에서 '6개월'이 든 줄."""
    hits, answer = ask(run, QUESTION)
    print(f"  [{run.recipe.name}] 답: {answer.text()}")
    for hit in hits:
        if hit.chunk.doc_id != "rte-01":
            continue
        for line in hit.chunk.text.splitlines():
            if MARK.search(line):
                print(f"    넣은 청크 rte-01: {' '.join(line.split())}")


if __name__ == "__main__":
    main()
