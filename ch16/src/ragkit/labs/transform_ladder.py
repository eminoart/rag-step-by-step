"""10장 표: 질문 쪽 세 칸 · 문서 쪽 한 칸 · 겹쳐 쓰기 한 칸.

uv run python -m ragkit.labs.transform_ladder

기준은 2부 기본(벡터 검색, 리랭커 없음)이다. 칸마다 하나만 바꾸고 같은
평가 세트(fintech-v1 동결본 76문항, 점수는 답 있음 67)로 잰다.
질문 쪽 칸은 질문마다 더 드는 지연(API 왕복)과 비용을, 문서 쪽 칸은
색인 때 한 번 드는 비용을 옆에 둔다. 마지막에 결과 전에 정한 규칙으로
2부 기본을 바꿀지 정하고, 정답성은 보고만 한다.
응답·벡터는 cache/ch10-*에서 재생한다(키 없이 됨).
"""

from ragkit.cost import CostLog
from ragkit.labs.fintech import (
    answer_rate, costs, mean_ci, metric_values, print_cost,
)
from ragkit.labs.keyword import paired_ci, prepare
from ragkit.labs.rerank_runs import ci_text
from ragkit.labs.transform_runs import (
    BUDGET, CONTEXT, COST_CAP, KINDS, PRICE_DAY, Cell, answer_and_grade,
    base_cell, best_query, build_context, choose, context_cell, passes,
    profile, query_cell, tally, transform_all,
)

METRICS = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "recall@5": "Recall@5"}


def main() -> None:
    log = costs()
    setup = prepare(log)
    print_profile(setup.items)
    base = base_cell(setup)
    index = build_context(setup, log)
    context = context_cell(setup, index)
    done = {k: transform_all(setup, k, log) for k in KINDS}
    queries = [query_cell(setup, k, done[k]) for k in KINDS]
    top = best_query(queries)
    kind = next(k for k in KINDS if KINDS[k] == top.name)
    both = query_cell(setup, kind, done[kind], index)
    cells = queries + [context, both]
    print(f"[10장 고쳐 묻기·문맥 붙이기] 답 있음 "
          f"{len(metric_values(base.run, 'hit@1'))}문항, 청크 "
          f"{len(setup.dense.chunks)}개, 기준 = 벡터 검색(2부 기본)")
    scores(base, [base] + cells)
    print(f"  겹쳐 쓰기 칸 = 질문 쪽 최고 칸({top.name}) + {CONTEXT}"
          "(Hit@1, 같으면 MRR@10으로 고름)")
    spend(cells)
    chosen = decide(base, queries + [context], both)
    graded = correctness(base, cells, chosen, context, log)
    budget(index, queries, graded)
    print_cost(log)


def print_profile(items: list) -> None:
    found = profile(items)
    n = len(items)
    print("[평가 세트] " + ", ".join(
        f"{name} {len(ids)}/{n}" for name, ids in found.items()))
    print("  짧은 질문 = 공백 빼고 15자 이하, 줄임말 = 영문 대문자·"
          "주담대 같은 줄임 꼴, 이어 묻기 = 그럼·아까 같은 말")
    for name in ("짧은 질문", "줄임말", "이어 묻기"):
        if found[name]:
            print(f"  {name}: {', '.join(found[name])}")


def scores(base: Cell, cells: list[Cell]) -> None:
    print("| 칸 | 바꾼 곳 | " + " | ".join(METRICS.values())
          + " | Hit@1 차이 | MRR@10 차이 |")
    print("|---|---|---|---|---|---|---|")
    for cell in cells:
        values = [mean_ci(list(metric_values(cell.run, m).values()))
                  for m in METRICS]
        diffs = ["-" if cell is base else
                 ci_text(paired_ci(base.run, cell.run, m))
                 for m in ("hit@1", "mrr@10")]
        print(f"| {cell.name} | {cell.side} | "
              + " | ".join(values + diffs) + " |")
    print("  점수 [95% 구간], 차이는 벡터 검색 대비 짝 차이(1,000번·시드 0)")


def spend(cells: list[Cell]) -> None:
    print("[지연·비용] 질문마다 더 드는 것과 색인 때 한 번 드는 것")
    print("| 칸 | 추가 지연 p50 | p95 | 1,000번 물을 때 | 색인 때 한 번 |")
    print("|---|---|---|---|---|")
    for c in cells:
        per = f"${c.per_1000:.2f}" if c.asks_llm else "$0"
        index = f"${c.index_usd:.4f}" if c.index_usd else "-"
        print(f"| {c.name} | {c.p50:.2f}초 | {c.p95:.2f}초 | {per} "
              f"| {index} |")
    print("  지연 = 바꾸기 호출(이 환경의 API 왕복). 새 글 임베딩은 원 "
          "질문 임베딩을 대신하므로 빼고 셈")
    print("  비용은 바꾸기 + 새 글 임베딩, prices.toml(실행일 단가)")


def decide(base: Cell, singles: list[Cell], both: Cell) -> Cell | None:
    print("[판정] 결과 전에 정한 규칙: Hit@1·MRR@10 짝 차이 구간이 둘 다 "
          "0보다 큼")
    print(f"  질문 쪽은 추가 지연 p95 ≤ {BUDGET:.0f}초, 1,000번당 추가 "
          f"비용 ≤ ${COST_CAP:.0f}도. 문서 쪽 색인 비용은 보고만")
    for cell in singles + [both]:
        ok, cis = passes(base.run, cell)
        extra = (f", p95 {cell.p95:.2f}초, ${cell.per_1000:.2f}"
                 if cell.asks_llm else "")
        print(f"  {cell.name}: " + ", ".join(
            f"{METRICS[m]} {ci_text(ci)}" for m, ci in cis.items())
              + f"{extra} → {'통과' if ok else '못 넘음'}")
    chosen = choose(base.run, singles, both)
    if chosen is None:
        print("  → 어느 칸도 넘지 못함: 2부 기본은 벡터 검색 그대로")
    else:
        print(f"  → 2부 기본: 벡터 검색 + {chosen.name}")
    return chosen


def correctness(base: Cell, cells: list[Cell], chosen: Cell | None,
                context: Cell, log) -> list[tuple[Cell, CostLog]]:
    """기준선과 통과한 칸·최종 칸만 답하고 채점한다(정답성만).
    넘은 칸이 없으면 최종 칸은 컨텍스트 검색(결과 전에 정함)."""
    final = chosen or context
    picked = [c for c in cells if passes(base.run, c)[0]]
    if final not in picked:
        picked.append(final)
    graded = []
    for cell in [base] + picked:
        own = CostLog(log.path)  # 칸마다 따로 세고 로그 파일에도 남김
        answer_and_grade(cell.run, own)
        log.entries += own.entries
        graded.append((cell, own))
    print(f"[정답성] 기준선·통과 칸·최종 칸({final.name})만"
          "(judge-v2, 보고만)")
    for cell in [base] + picked:
        line = f"  {cell.name}: {answer_rate(cell.run.grades, 'correct')}"
        if cell is not base:
            line += ", 짝 차이 " + ci_text(
                paired_ci(base.run, cell.run, "correct"))
        print(line)
    return graded[1:]  # 기준선은 7장 답·채점 재생


def budget(index, queries: list[Cell], graded) -> None:
    """처음부터 키로 돌리면 드는 돈(캐시 재생이면 0원)."""
    print(f"[예상 비용] 캐시 없이 처음 돌릴 때(실행일 단가 / {PRICE_DAY} "
          "단가). 캐시 재생이면 $0")
    print("| 무엇 | 호출 | 입력·출력 토큰 | 실행일 | 2027-01-01부터 |")
    print("|---|---|---|---|---|")
    rows = [("문맥 만들기(청크마다)", index.gen),
            ("문맥 붙인 청크 임베딩", index.embed)]
    rows += [(f"정답성: {c.name} 답 + 채점", log) for c, log in graded]
    for name, log in rows:
        now, later = tally(log), tally(log, PRICE_DAY)
        print(f"| {name} | {now['calls']} | {now['input']:,} · "
              f"{now['output']:,} | ${now['usd']:.4f} | "
              f"${later['usd']:.4f} |")
    for cell in queries:
        usd, n = sum(cell.usd), len(cell.usd)
        a, b, e = cell.tokens
        print(f"| {cell.name}(바꾸기 {n} + 임베딩 {n}) | {2 * n} | "
              f"{a:,} · {b:,}(임베딩 {e:,}) | ${usd:.4f} | ${usd:.4f} |")

if __name__ == "__main__":
    main()
