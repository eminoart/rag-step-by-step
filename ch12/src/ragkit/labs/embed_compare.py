"""임베딩 모델 고르기(11장 1절): 같은 평가 세트로 모델만 바꾼다.

uv sync --locked --group open
uv run python -m ragkit.labs.embed_compare

Gemini 임베딩(2부 기본) / 768차원 참고 칸 / bge-m3 / e5-small.
오픈 모델 벡터는 cache/ch11-open/에서 재생한다(모델 없이, 키 없이).
캐시가 없거나 글이 바뀌었으면 모델을 내려받아 CPU로 임베딩한다.
"""

from ragkit.embed import BGE_M3, E5_SMALL, GEMINI, GEMINI_768
from ragkit.labs.dims import memory_mb
from ragkit.labs.fintech import costs, mean_ci, metric_values, print_cost
from ragkit.labs.keyword import RANK_METRICS, paired_ci, prepare
from ragkit.labs.model_runs import cut_run, gemini_index, open_run
from ragkit.labs.rerank_runs import ci_text

METRICS = ("hit@1", "mrr@10", "recall@5")


def main() -> None:
    log = costs()
    setup = prepare(log)
    base = cut_run(setup, GEMINI.dim, "Gemini 임베딩(2부 기본)")
    short = cut_run(setup, GEMINI_768.dim, "Gemini 768차원(참고)")
    bge, bge_v = open_run(setup, BGE_M3, "bge-m3")
    e5, e5_v = open_run(setup, E5_SMALL, "multilingual-e5-small")
    runs = [base, short, bge, e5]
    n = sum(1 for i in setup.items if i.answerable)
    print(f"[11장 임베딩 모델] 답 있음 {n}문항, 청크 "
          f"{len(setup.dense.chunks)}개, 기준 = Gemini 임베딩(2부 기본)")
    scores(base, runs)
    index = gemini_index(setup)
    print("[고를 때 볼 것] 색인 = 청크 전부를 한 번 임베딩")
    print("| 칸 | 차원 | 색인 시간 또는 비용 | 문서 외부 전송 "
          "| 10만 개 저장 |")
    print("|---|---|---|---|---|")
    api = f"${index['usd']:.4f}({index['input']:,}토큰, API)"
    rows = [(base, GEMINI.dim, api, "있음(Google)"),
            (short, GEMINI_768.dim, "같은 벡터의 앞부분", "있음(Google)"),
            (bge, BGE_M3.dim, f"{bge_v.index_seconds:.1f}초({bge_v.device})",
             "없음"),
            (e5, E5_SMALL.dim, f"{e5_v.index_seconds:.1f}초({e5_v.device})",
             "없음")]
    for run, dim, cost, sent in rows:
        print(f"| {run.recipe.name} | {dim:,} | {cost} | {sent} "
              f"| {memory_mb(dim):,.0f}MB |")
    print("  저장 = float32 벡터 10만 개(3장 labs.dims와 같은 셈)")
    print_cost(log)


def scores(base, runs) -> None:
    print("| 칸 | Hit@1 | MRR@10 | Recall@5 | Hit@1 차이 | MRR@10 차이 |")
    print("|---|---|---|---|---|---|")
    for run in runs:
        cells = [mean_ci(list(metric_values(run, m).values()))
                 for m in METRICS]
        if run is base:
            diffs = ["-", "-"]
        else:
            diffs = [ci_text(paired_ci(base, run, m)) for m in RANK_METRICS]
        print(f"| {run.recipe.name} | " + " | ".join(cells + diffs) + " |")
    print("  점수 [95% 구간], 차이는 Gemini 임베딩 대비 짝 차이"
          "(1,000번·시드 0)")


if __name__ == "__main__":
    main()
