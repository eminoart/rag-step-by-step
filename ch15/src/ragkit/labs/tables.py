"""표를 글로 펴는 세 방법 + 그림 경로를 표 근거 문항으로 잰다(7장).

uv run python -m ragkit.labs.tables

네 칸 모두 PDF는 pdfplumber로 표를 찾고 청크는 500/100이다.
  (가) 행마다 문장  (나) Markdown 표  (다) HTML 표
  (라) 그림 경로: 표 근거 문항이 가리키는 PDF 쪽과 금리·수수료 안내
       세 문서의 모든 쪽을 PNG로 바꿔 gemini-3.8-flash가 Markdown 표로
       옮긴 글을 (나) 자리에 넣는다(색인 때 한 번)
그림 경로의 비용·지연은 응답 usage_metadata와 호출 시간으로 잰다.
응답은 cache/ch07-vision.jsonl에서 재생된다.
"""

import time
from dataclasses import replace
from pathlib import Path

import pdfplumber

from ragkit.config import CACHE_DIR, SYNTH_MODEL
from ragkit.cost import estimate_usd, load_prices
from ragkit.eval.fintech_set import load_fin_facts
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import (
    FACTS_FILE, FIN_DIR, PARSED, answer_rate, answer_run, costs,
    grade_run, judge, mean_ci, metric_values, open_fintech, print_cost,
    search_run, tagged,
)
from ragkit.llm import GeminiLLM
from ragkit.parse import ReadConfig
from ragkit.vision import DPI, TableReader

VISION_CACHE = "ch07-vision"
RATE_DOCS = ("rte-01", "rte-02", "rte-03")  # 금리·수수료 안내: 모든 쪽
STYLES = {"(가) 행마다 문장": "rows", "(나) Markdown 표": "markdown",
          "(다) HTML 표": "html"}


def image_pages(items, table_ids: set[str]) -> list[tuple[str, int]]:
    """그림으로 읽힐 (문서 id, 쪽): 표 근거 문항의 값이 보이는 PDF 쪽."""
    fin_docs, facts, _ = load_fin_facts(FACTS_FILE)
    by_key = {f["key"]: f for f in facts}
    pages = set()
    for item in items:
        if item.id not in table_ids or not item.facts:
            continue
        fact = by_key[item.facts[0]]
        if fin_docs[fact["doc_id"]]["format"] == "pdf":
            pages |= {(fact["doc_id"], p) for p in fact["value_pages"]}
    for doc_id in RATE_DOCS:
        pages |= {(doc_id, p) for p in range(1, fin_docs[doc_id]["pages"]
                                             + 1)}
    return sorted(pages)


def pdf_file(doc_id: str) -> Path:
    fin_docs, _, _ = load_fin_facts(FACTS_FILE)
    return Path("data") / fin_docs[doc_id]["file"]


def read_images(pages, log) -> tuple[dict, list]:
    """쪽마다 그림 → Markdown 표(캐시에 있으면 재생)."""
    llm = GeminiLLM(SYNTH_MODEL, gen_config={
        "thinking_config": {"thinking_level": "low"}})
    reader = TableReader(llm, CACHE_DIR / f"{VISION_CACHE}.jsonl", log)
    out, records = {}, []
    with friendly_errors():
        for doc_id, page in pages:
            t = reader.read(pdf_file(doc_id), page)
            out[(doc_id, page)] = t.text
            records.append(t)
    return out, records


def text_seconds(pages) -> float:
    """글 경로(pdfplumber 표 찾기)가 같은 쪽들에 쓴 시간(이 컴퓨터)."""
    start = time.perf_counter()
    for doc_id, page in pages:
        with pdfplumber.open(pdf_file(doc_id)) as pdf:
            pdf.pages[page - 1].extract_tables()
    return time.perf_counter() - start


def main() -> None:
    items, meta = open_fintech()
    log = costs()
    jg = judge(log)
    table = tagged(items, "표 근거")
    pages = image_pages(items, table)
    page_tables, records = read_images(pages, log)
    recipes = [replace(PARSED, name=name, read=ReadConfig(tables=style))
               for name, style in STYLES.items()]
    recipes.append(replace(PARSED, name="(라) 그림 → Markdown 표",
                           read=ReadConfig(tables="markdown"),
                           images=True))
    print(f"[평가 세트] {meta['name']}({meta['status']}), 표 근거 "
          f"{len(table)}문항, 그림으로 읽힌 쪽 {len(pages)}개"
          f"({len({d for d, _ in pages})}개 문서)")
    print("| 표 처리 | Recall@5 | MRR@10 | 정답성 |")
    print("|---|---|---|---|")
    for recipe in recipes:
        run = search_run(recipe, items, log,
                         page_tables if recipe.images else None)
        answer_run(run, only=table)
        grade_run(jg, run, faith=False)
        r5 = list(metric_values(run, "recall@5", table).values())
        mrr = list(metric_values(run, "mrr@10", table).values())
        print(f"| {recipe.name} | {mean_ci(r5)} | {mean_ci(mrr)} | "
              f"{answer_rate(run.grades, 'correct')} |")
    print_vision(records, pages)
    print_cost(log)


def print_vision(records, pages) -> None:
    calls = len(records)
    tokens_in = sum(r.usage.input_tokens or 0 for r in records)
    tokens_out = sum(r.usage.output_tokens or 0 for r in records)
    prices = load_prices()
    usd = sum(estimate_usd(SYNTH_MODEL, r.usage, prices) for r in records)
    seconds = [r.seconds for r in records]
    print(f"[그림 경로] {SYNTH_MODEL}(생각 low), PNG {DPI}dpi, {calls}쪽: "
          f"입력 {tokens_in:,}토큰(쪽당 평균 {tokens_in / calls:,.0f}) · "
          f"출력 {tokens_out:,}토큰, 추정 ${usd:.4f}(prices.toml)")
    print(f"  지연: 쪽당 평균 {sum(seconds) / calls:.1f}초, 가장 긴 쪽 "
          f"{max(seconds):.1f}초(처음 부른 때, 캐시 기록)")
    print(f"  글 경로(pdfplumber 표 찾기) 같은 {calls}쪽: "
          f"{text_seconds(pages):.1f}초(이 컴퓨터, API 없음)")


if __name__ == "__main__":
    main()
