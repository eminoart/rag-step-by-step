"""9장 한 칸: 같은 후보 20개를 LLM에게 줄 세우게 하면(결정 7).

uv run python -m ragkit.labs.llm_rank

후보는 리랭커와 같은 하이브리드 RRF 상위 20이다. gemini-3.5-flash-lite에
번호 붙인 청크 20개를 한 번에 넘기고 번호 목록(JSON)을 받는다.
점수·질문당 지연·비용을 리랭커 A·B의 후보 20 칸 옆에 둔다.
응답은 cache/ch09-llmrank.jsonl에서 재생한다(키 없이 됨).
"""

from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs, mean_ci, metric_values, print_cost
from ragkit.labs.keyword import paired_ci, prepare
from ragkit.labs.rerank_runs import (
    LLM_POOL, Cell, candidates, ci_text, passes, pool_cell, rerank_cell,
)
from ragkit.llm_rank import LLMRanker
from ragkit.rerank import LARGE, SMALL, Reranker


def main() -> None:
    log = costs()
    setup = prepare(log)
    base = Cell(setup.dense, [0.0] * len(setup.items), "-")
    pool = candidates(setup)
    n = LLM_POOL
    with friendly_errors():
        cells = [
            pool_cell(setup, pool, n),
            rerank_cell(setup, pool, Reranker(SMALL), n, f"A 후보 {n}"),
            rerank_cell(setup, pool, Reranker(LARGE), n, f"B 후보 {n}"),
            rerank_cell(setup, pool, LLMRanker(log), n, f"LLM 후보 {n}"),
        ]
    llm = cells[-1]
    print(f"[LLM 순위] 같은 RRF 후보 {n}개, 76문항(점수는 답 있음 67)")
    print("| 칸 | Hit@1 | MRR@10 | Hit@1 차이 | MRR@10 차이 "
          "| p50 | p95 | 76문항 비용 |")
    print("|---|---|---|---|---|---|---|---|")
    for cell in [base] + cells:
        print(row(base, cell))
    print("  차이는 벡터 검색 대비 짝 차이, 지연은 질문당 초"
          "(A·B는 이 장비 CPU, LLM은 API 왕복)")
    per = llm.usd / len(llm.seconds)
    print(f"  LLM 칸 비용: 76문항 ${llm.usd:.4f}, 질문당 ${per:.6f}"
          f", 1,000번 물으면 약 ${per * 1000:.2f}(prices.toml)")
    st = llm.statuses
    print(f"  응답 상태: 번호를 모두 받음 {st['모두']}, 일부만 받아 나머지를"
          f" 원래 차례로 붙임 {st['일부']}, JSON 깨짐 {st['깨짐']}")
    ok, _ = passes(base.run, llm)
    print(f"  (참고) 결정 6 규칙에 대면: {'통과' if ok else '못 넘음'}"
          "(결정 7대로 이 칸은 비교만 하고 쓰지 않는다)")
    print_cost(log)


def row(base: Cell, cell: Cell) -> str:
    values = [mean_ci(list(metric_values(cell.run, m).values()))
              for m in ("hit@1", "mrr@10")]
    if cell is base:
        diffs = ["-", "-"]
    else:
        diffs = [ci_text(paired_ci(base.run, cell.run, m))
                 for m in ("hit@1", "mrr@10")]
    cost = f"${cell.usd:.4f}" if cell.usd else "-"
    return (f"| {cell.name} | " + " | ".join(values + diffs)
            + f" | {cell.p50:.2f} | {cell.p95:.2f} | {cost} |")


if __name__ == "__main__":
    main()
