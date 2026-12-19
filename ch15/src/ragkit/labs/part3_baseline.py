"""3부 기준선과 버전 필터(12장): 2부 최종을 새 문서에 그대로 돌린다.

uv run python -m ragkit.labs.part3_baseline

① 2부 최종 그대로: 벡터 검색(3,072차원), structure-500, 최신 버전만,
   리랭커 없음, 답 ③ 구조화 출력, 채점 judge-v2(정답성만)
② + 버전 필터: 질문에 버전(v1.35·1.36)이 있으면 그 버전만, 없으면 ①과 같다
버전 지정 문항에서 ①이 떨어지는지, ②가 되찾는지를 태그별로 본다.
마지막 줄은 인덱스 실험이 쓸 768차원 칸(②와 같은 필터, 참고).
"""

import time

import numpy as np

from ragkit.index.flat import FlatIndex
from ragkit.labs.fintech import (
    answer_llm, answer_run, grade_run, judge, mean_ci, metric_values,
    paired, print_cost,
)
from ragkit.labs.index_rules import DIM
from ragkit.labs.techdocs import (
    ANSWER_CACHE, JUDGE_CACHE, VERSIONS, Setup, flat_run, keep_for,
    prepare, tagged_ids,
)

METRICS = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "recall@5": "Recall@5",
           "correct": "정답성"}


def describe(setup: Setup) -> None:
    items, c = setup.items, setup.corpus
    tagged = {v: len(tagged_ids(items, v)) for v in VERSIONS}
    print(f"[평가 세트] {setup.meta['name']}: {len(items)}문항(답 있음 "
          f"{sum(i.answerable for i in items)}·답 없음 "
          f"{sum(not i.answerable for i in items)}), 버전 지정 "
          f"{sum(tagged.values())}(" + ", ".join(
              f"{v} {n}" for v, n in tagged.items()) + ")")
    per = {v: sum(d.meta["version"] == v for d in c.docs) for v in VERSIONS}
    size = np.mean([len(x.text) for x in c.chunks])
    print(f"[문서] {len(c.docs):,}개(" + ", ".join(
        f"{v} {n}" for v, n in per.items()) + f"), 청크 "
        f"{len(c.chunks):,}개(structure-500, 평균 {size:.0f}자)")


def search_time(setup: Setup, dim: int | None) -> str:
    """질문 하나씩 전수 검색 시간(평가 세트 질문, 버전 필터 포함)."""
    vectors = setup.corpus.vectors if dim is None else \
        setup.corpus.cut(dim)
    flat = FlatIndex()
    flat.add(vectors)
    queries = setup.queries[:, :vectors.shape[1]]
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    times = []
    for item, query in zip(setup.items * 2, np.vstack([queries] * 2)):
        keep = keep_for(setup, item.question, True)
        start = time.perf_counter()
        flat.search(query, 10, keep)
        times.append((time.perf_counter() - start) * 1000)
    times = times[len(setup.items):]  # 앞 한 바퀴는 데우기
    p50, p95 = np.percentile(times, [50, 95])
    mb = vectors.nbytes / 1e6
    return (f"{vectors.shape[1]:,}차원 {len(vectors):,}개({mb:,.0f}MB): "
            f"p50 {p50:.2f}ms, p95 {p95:.2f}ms")


def grade(setup: Setup, run) -> None:
    answer_run(run, None, answer_llm(setup.log, ANSWER_CACHE))
    grade_run(judge(setup.log, JUDGE_CACHE, ()), run, faith=False)


def board(base, new, items) -> None:
    print(f"| 지표 | {base.recipe.name} | {new.recipe.name} | ② − ① |")
    print("|---|---|---|---|")
    for m, label in METRICS.items():
        cells = [mean_ci(list(metric_values(r, m).values()))
                 for r in (base, new)]
        print(f"| {label} | " + " | ".join(cells)
              + f" | {paired(base, new, m)} |")
    print("[버전 지정별] Hit@1 · MRR@10 · 정답성 (① → ②)")
    for version in (*VERSIONS, "-"):
        ids = tagged_ids(items, version) & set(metric_values(base,
                                                             "hit@1"))
        name = "버전 없음" if version == "-" else f"버전 {version}"
        parts = []
        for m in ("hit@1", "mrr@10", "correct"):
            a = np.mean(list(metric_values(base, m, ids).values()))
            b = np.mean(list(metric_values(new, m, ids).values()))
            parts.append(f"{a:.2f} → {b:.2f}")
        print(f"  {name}({len(ids)}문항): " + " · ".join(parts)
              + f" | Hit@1 차이 {paired(base, new, 'hit@1', ids)}")


def main() -> None:
    setup = prepare()
    describe(setup)
    print("[전수 검색 시간] 질문 하나, 상위 10, 버전 필터 포함")
    print(f"  {search_time(setup, None)}")
    print(f"  {search_time(setup, DIM)}")
    base = flat_run(setup, "① 2부 최종 그대로(최신 버전만)", False)
    new = flat_run(setup, "② + 버전 필터", True)
    for run in (base, new):
        grade(setup, run)
    board(base, new, setup.items)
    cut = flat_run(setup, f"② {DIM}차원", True, DIM)
    print(f"[참고] ② {DIM}차원(인덱스 실험 칸): Hit@1 "
          f"{mean_ci(list(metric_values(cut, 'hit@1').values()))}, "
          f"MRR@10 "
          f"{mean_ci(list(metric_values(cut, 'mrr@10').values()))}, "
          f"② 대비 Hit@1 {paired(new, cut, 'hit@1')}, "
          f"MRR@10 {paired(new, cut, 'mrr@10')}")
    print("  점수 [95% 구간], 차이는 같은 문항끼리 짝지은 부트스트랩"
          "(1,000번·시드 0)")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
