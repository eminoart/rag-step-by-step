"""인덱스 판정표(12장): '잃지 않기' 규칙으로 지금 규모와 100만 개.

uv run python -m ragkit.labs.index_verdict

후보는 FAISS IVF(nprobe 1·4·16·64)와 FAISS HNSW(M 16·32 × ef 16·64·
256). 직접 짠 인덱스는 원리용이라 후보에 넣지 않는다(속도는 FAISS로).
②·③은 실제 문서로 지금 잰다. ①·메모리는 지금 규모는 지금 재고,
100만 개는 labs.scale의 기록(cache/ch12-scale.json)을 읽는다.
규칙은 labs/index_rules.py(결과를 보기 전에 정함) 그대로다.
"""

import sys

from ragkit.index.base import retuned
from ragkit.index.faiss_store import FaissHNSW, FaissIVF
from ragkit.index.flat import FlatIndex
from ragkit.labs import index_rules as rules
from ragkit.labs.fintech import mean_ci, metric_values, print_cost
from ragkit.labs.index_runs import (
    EF_CONSTRUCTION, EFS, HNSW_M, NPROBES, ann_recall, eval_diffs,
    exact_top, flat768, key_of, latency_ms, mb, nlist_for, probe,
    read_scale, run_of, search_all,
)
from ragkit.labs.part3_baseline import grade
from ragkit.labs.techdocs import evalset_line, flat_run, prepare

MARK = {True: "○", False: "×"}


def candidates(vectors):
    ivf = FaissIVF(nlist_for(len(vectors)))
    ivf.add(vectors)
    yield from (retuned(ivf, nprobe=n) for n in NPROBES)
    for m in HNSW_M:
        hnsw = FaissHNSW(m, ef_construction=EF_CONSTRUCTION)
        hnsw.add(vectors)
        yield from (retuned(hnsw, ef_search=ef) for ef in EFS)


def at_target(scale: dict, key: str) -> dict:
    rows = [r for r in scale["rows"]
            if r["size"] == rules.TARGET and r["key"] == key]
    if not rows:
        sys.exit(f"규모 기록에 {rules.TARGET:,}개 '{key}' 줄이 없습니다."
                 "\n  먼저 uv run python -m ragkit.labs.scale --fresh")
    return rows[0]


def measure(setup, base, index, p, exact, vectors, scale):
    ids, _ = search_all(index, p)
    recall = ann_recall(exact[1], ids, vectors, p.queries)
    d = eval_diffs(setup, base, run_of(setup, index))
    upper = {m: d[m][3] for m in rules.METRICS}
    _, p95 = latency_ms(index, p)
    far = at_target(scale, key_of(index))
    now = rules.Candidate(index.name, p95, recall, upper, index.nbytes())
    big = rules.Candidate(far["name"], far["p95"], recall, upper,
                          far["nbytes"])
    return now, big


def print_rules() -> None:
    print(f"[규칙] ① 검색 p95 ≤ {rules.P95_LIMIT_MS:.0f}ms ② ANN 재현율"
          f"@{rules.RECALL_K} ≥ {rules.RECALL_MIN} ③ Hit@1·MRR@10 짝 차이 "
          "구간 위 끝 ≥ 0 → 셋을 넘은 것 중 메모리 최소, 전수가 ①을 "
          "넘으면 전수 유지(labs/index_rules.py)")


def table(pairs) -> None:
    print("| 후보 | ② 재현율 | ③ 위 끝 Hit@1 · MRR@10 | ① p95 지금 | "
          f"메모리 지금 | ① p95 {rules.TARGET:,}개 | 메모리 "
          f"{rules.TARGET:,}개 | 지금 ①②③ | {rules.TARGET:,}개 ①②③ |")
    print("|---|---|---|---|---|---|---|---|---|")
    for now, big in pairs:
        u = now.upper
        print(f"| {now.name} | {now.recall:.3f} | {u['hit@1']:+.2f} · "
              f"{u['mrr@10']:+.2f} | {now.p95_ms:.2f} | {mb(now.nbytes)} "
              f"| {big.p95_ms:.2f} | {mb(big.nbytes)} | "
              + "".join(MARK[x] for x in rules.checks(now)) + " | "
              + "".join(MARK[x] for x in rules.checks(big)) + " |")


def decide(label: str, flat_p95: float, flat_bytes: int, cands) -> str:
    chosen = rules.choose(flat_p95, cands)
    why = (f"전수 p95 {flat_p95:.2f}ms ≤ {rules.P95_LIMIT_MS:.0f}ms"
           if flat_p95 <= rules.P95_LIMIT_MS else
           f"전수 p95 {flat_p95:.2f}ms > {rules.P95_LIMIT_MS:.0f}ms")
    passed = [c.name for c in cands if rules.passes(c)]
    print(f"→ [{label}] {why}, 세 조건을 넘은 후보 {len(passed)}개"
          f" → {chosen}" + (f"(전수 메모리 {mb(flat_bytes)})"
                            if chosen == rules.FLAT else ""))
    return chosen


def ivf_note(chosen: str, size: int) -> None:
    """IVF는 규모마다 nlist(√N)가 달라 같은 nprobe라도 보는 몫이 준다."""
    if "IVF" not in chosen:
        return
    n = next(n for n in NPROBES if f"nprobe {n})" in chosen)
    now, far = nlist_for(size), nlist_for(rules.TARGET)
    print(f"  주의: nprobe {n}에서 보는 군집 몫이 지금 {n}/{now}"
          f"({min(n / now, 1):.0%})에서 {rules.TARGET:,}개 {n}/{far:,}"
          f"({n / far:.0%})로 준다. ②는 지금 규모 값이라 목표 규모의"
          " 재현율은 더 낮을 수 있다(늘린 벡터의 재현율은 재지 않음)")


def main() -> None:
    setup = prepare()
    scale = read_scale()
    if not scale:
        sys.exit("규모 기록이 없습니다. 먼저 uv run python -m "
                 "ragkit.labs.scale --fresh")
    vectors = setup.corpus.cut(rules.DIM)
    p = probe(setup)
    exact = exact_top(vectors, p)
    base = flat768(setup)
    print(evalset_line(setup))
    print_rules()
    pairs = [measure(setup, base, index, p, exact, vectors, scale)
             for index in candidates(vectors)]
    table(pairs)
    flat = FlatIndex()
    flat.add(vectors)
    _, flat_now = latency_ms(flat, p)
    flat_far = at_target(scale, f"전수 {rules.DIM}")
    now = decide(f"지금 {len(vectors):,}개", flat_now, flat.nbytes(),
                 [a for a, _ in pairs])
    far = decide(f"목표 {rules.TARGET:,}개(②·③은 실제 문서 값)",
                 flat_far["p95"], flat_far["nbytes"],
                 [b for _, b in pairs])
    ivf_note(far, len(vectors))
    final_cell(setup, now, vectors)
    print_cost(setup.log)


def final_cell(setup, chosen: str, vectors) -> None:
    """지금 규모의 판정이 3부 최종 칸(13장 기준선). 정답성도 매긴다."""
    if chosen == rules.FLAT:
        run = flat_run(setup, "② + 버전 필터(전수, 3,072차원)", True)
    else:
        index = next(i for i in candidates(vectors) if i.name == chosen)
        run = run_of(setup, index, f"② + {chosen}")
    grade(setup, run)
    cells = [mean_ci(list(metric_values(run, m).values()))
             for m in ("hit@1", "mrr@10", "recall@5", "correct")]
    print(f"[3부 최종 칸] {run.recipe.name}: Hit@1 {cells[0]}, MRR@10 "
          f"{cells[1]}, Recall@5 {cells[2]}, 정답성 {cells[3]}")


if __name__ == "__main__":
    main()
