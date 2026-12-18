"""칸마다 law-v1을 돌린다(14장 2단계): 검색 → 답 → 채점, 지연·비용 기록.

uv run python -m ragkit.labs.graph_runs            # 기록·캐시 재생
uv run python -m ragkit.labs.graph_runs --fresh    # 실제로 불러 잼(키)

--fresh는 law-v1 77문항 × 6칸을 한 번씩(graph_rules.RUNS) 실제로
부른다. 문항마다 여섯 칸을 차례로 돌려 시간대 차이가 칸에 몰리지 않게
한다. 질의 임베딩·검색(넓히기 포함)·생성을 단계로 재고 트레이스를
cache/ch14-latency.jsonl에 남긴다. 이때 받은 답은 답 캐시(ch14-answers)
에도 덧붙여, 재생 때 같은 답을 채점한다. 검색에는 캐시의 질문 벡터를
써서 어느 칸이든 같은 시작 조각에서 출발한다.
채점(judge-v2 정답성·충실도)은 재생 때 한다(ch14-judge 캐시).
"""

import argparse
import time
from dataclasses import dataclass, field

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR
from ragkit.eval.answer_metrics import Grade
from ragkit.eval.answer_metrics import scores as answer_scores
from ragkit.eval.evalset import EvalItem
from ragkit.generate import answer_with_citations
from ragkit.labs import graph_rules as rules
from ragkit.labs.answer_runs import Row
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import answer_llm, grade_row, judge, print_cost
from ragkit.labs.lawdocs import (
    ANSWER_CACHE, JUDGE_CACHE, RECORD, LawSetup, all_found, prepare,
    search,
)
from ragkit.labs.ops import status_of
from ragkit.llm import GeminiLLM
from ragkit.obs import (
    Tracer, UncachedLLM, config_hash, p50_p95, question_hash,
    read_traces,
)
from ragkit.pipeline import Hit, embed_texts

FINAL = "json"  # 답 ③ 구조화 출력(앞 부와 같음)


def cell_config(cell: rules.Cell) -> str:
    """트레이스의 설정 해시. 칸 이름과 넓히기 값이 들어간다."""
    return config_hash({"cell": cell.name, "hops": cell.hops,
                        "edges": list(cell.edges), "rerank": cell.rerank,
                        "k": rules.K, "start_k": rules.START_K,
                        "cap": rules.EXPAND_CAP,
                        "naive_max": rules.NAIVE_MAX, "prompt": FINAL})


# ---- 실제로 불러 재기(--fresh)

def measure(setup: LawSetup) -> None:
    tmp = RECORD.with_suffix(".partial")
    tmp.unlink(missing_ok=True)
    tracer = Tracer(tmp)
    embed = UncachedLLM(GeminiLLM(), setup.log)
    llm = answer_llm(setup.log, ANSWER_CACHE)
    titles = setup.titles()
    warm = setup.items[0]  # 연결 준비 시간은 재지 않는다
    embed_texts(embed, [warm.question], "query")
    for n, (item, query) in enumerate(zip(setup.items, setup.queries)):
        for cell in rules.CELLS:
            llm.records = {}  # 늘 실제로 부르고 답은 캐시에 덧붙인다
            traced(setup, cell, item, query, embed, llm, titles, tracer)
        if (n + 1) % 10 == 0:
            print(f"  {n + 1}문항 끝", flush=True)
    tmp.replace(RECORD)


def traced(setup, cell, item, query, embed, llm, titles, tracer) -> None:
    log = setup.log
    with tracer.trace(item.question, cell_config(cell), "gemini") as t:
        with t.span("embed", log):
            embed_texts(embed, [item.question], "query")
        with t.span("search"):
            hits, _ = search(setup, cell, item.question, query)
        with t.span("generate", log):
            answer = answer_with_citations(llm, FINAL, item.question,
                                           hits, titles)
        t.status = status_of(answer)


# ---- 재생: 칸마다 검색 → 답(캐시) → 채점(캐시)

@dataclass
class CellRun:
    cell: rules.Cell
    items: list[EvalItem]
    chunks: list
    names: dict[str, str]  # 문서 id → 제목
    contexts: dict[str, list[Hit]] = field(default_factory=dict)
    grown: dict[str, list[str]] = field(default_factory=dict)
    rows: list[Row] = field(default_factory=list)
    grades: dict[str, Grade] = field(default_factory=dict)
    traces: list[dict] = field(default_factory=list)

    def hits(self, item: EvalItem) -> list[Hit]:
        return self.contexts[item.id]

    def titles(self) -> dict[str, str]:
        return self.names

    def row(self, item_id: str) -> Row:
        return next(r for r in self.rows if r.item.id == item_id)


def run_cell(setup: LawSetup, cell: rules.Cell,
             llm: CachedLLM) -> CellRun:
    run = CellRun(cell, setup.items, setup.chunks, setup.titles())
    for item, query in zip(setup.items, setup.queries):
        hits, grown = search(setup, cell, item.question, query)
        run.contexts[item.id], run.grown[item.id] = hits, grown
        a = answer_with_citations(llm, FINAL, item.question, hits,
                                  run.names)
        run.rows.append(Row(item, a.text(), a.refused, a.stage, "", a))
    return run


def run_all(setup: LawSetup, grade: bool = True) -> list[CellRun]:
    llm = answer_llm(setup.log, ANSWER_CACHE)
    jg = judge(setup.log, JUDGE_CACHE, ())
    traces = read_traces(RECORD)
    runs = []
    with friendly_errors():
        for cell in rules.CELLS:
            run = run_cell(setup, cell, llm)
            if grade:
                run.grades = {r.item.id: grade_row(jg, run, r)
                              for r in run.rows}
            mine = cell_config(cell)
            run.traces = [t for t in traces if t["config"] == mine]
            runs.append(run)
    return runs


# ---- 칸별 숫자

def values(run: CellRun, metric: str, kind: str | None = None
           ) -> dict[str, float]:
    """문항 id → 값. metric은 found(근거 조문 전부 회수)·답변 지표."""
    out = {}
    for item in run.items:
        if kind and item.tags["type"] != kind:
            continue
        if metric == "found":
            if item.answerable:
                out[item.id] = all_found(item, run.contexts[item.id])
            continue
        s = answer_scores(run.grades[item.id])
        if metric in s:
            out[item.id] = s[metric]
    return out


def per_question_usd(run: CellRun) -> float:
    """질문당 비용(실행일 단가, 채점 뺌) = 트레이스 평균."""
    return float(np.mean([t["usd"] for t in run.traces]))


def p95_ms(run: CellRun) -> float:
    return p50_p95([t["ms"] for t in run.traces])[1]


def context_size(run: CellRun) -> tuple[float, float]:
    """컨텍스트 평균 조각 수·글자 수."""
    hits = list(run.contexts.values())
    return (float(np.mean([len(h) for h in hits])),
            float(np.mean([sum(len(x.chunk.text) for x in h)
                           for h in hits])))


def check_traces(runs: list[CellRun], n_items: int) -> None:
    """기록이 문항마다 한 줄씩 있는지(없으면 --fresh로 다시 잰다)."""
    for run in runs:
        got = {t["q_sha"] for t in run.traces}
        want = {question_hash(i.question) for i in run.items}
        if len(run.traces) != n_items * rules.RUNS or got != want:
            raise SystemExit(f"지연 기록이 모자랍니다: {RECORD} "
                             f"({run.cell.name}). 키를 넣고 --fresh")


def status_counts(run: CellRun) -> str:
    counts = {"answered": 0, "refused": 0, "check": 0, "error": 0}
    for t in run.traces:
        counts[t["status"]] += 1
    return "·".join(f"{v}" for v in counts.values())


def main() -> None:
    parser = argparse.ArgumentParser(description="14장 칸 돌리기")
    parser.add_argument("--fresh", action="store_true",
                        help="실제로 불러 지연·비용을 다시 잰다(키 필요)")
    args = parser.parse_args()
    setup = prepare()
    if args.fresh:
        start = time.perf_counter()
        with friendly_errors():
            measure(setup)
        print(f"[측정] {time.perf_counter() - start:,.0f}초 걸림")
    else:
        print(f"[기록] {RECORD}의 트레이스를 다시 보여 줍니다. 내 PC·키로 "
              "다시 재려면 --fresh")
    runs = run_all(setup, grade=False)
    check_traces(runs, len(setup.items))
    rows = read_traces(RECORD)
    print(f"[환경] law-v1 {len(setup.items)}문항 × {len(runs)}칸 × "
          f"{rules.RUNS}번 = {len(rows)}줄, 잰 날 {rows[0]['at'][:10]}")
    print("| 칸 | 조각 수 | 글자 수 | p50 ms | p95 ms | 질문당 $ | "
          "답함·거절·형식 실패·오류 |")
    print("|---|---|---|---|---|---|---|")
    for run in runs:
        n, size = context_size(run)
        p50, p95 = p50_p95([t["ms"] for t in run.traces])
        print(f"| {run.cell.name} | {n:.1f} | {size:,.0f} | {p50:,.0f} | "
              f"{p95:,.0f} | {per_question_usd(run):.6f} | "
              f"{status_counts(run)} |")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
