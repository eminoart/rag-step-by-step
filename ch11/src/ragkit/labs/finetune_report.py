"""미세조정 전후 점수표와 판정(11장 2절, 부록 ① 6단계).

uv run python -m ragkit.labs.finetune_report

labs.train_embed·labs.train_reranker가 남긴 벡터·점수·시간으로
표를 만든다(모델·키 없이 재생). 판정 규칙은 결과 전에 정했다.
  효과  원 모델 대비 짝 차이(보고만)
  채택  2부 기본(Gemini 벡터 검색) 대비 결정 6 규칙
고친 칸(--drop-shared로 학습한 기록이 있을 때만)은 판정 뒤에 따로
찍는다. 결과를 본 뒤 고친 칸이라 판정·2부 최종에 쓰지 않는다.
"""

import sys

from ragkit.embed import E5_SMALL
from ragkit.labs.fintech import costs, mean_ci, metric_values, print_cost
from ragkit.labs.keyword import paired_ci, prepare
from ragkit.labs.model_runs import (
    BUDGET, E5_CLEAN, E5_TUNED, POOL, adopt, clean_a, open_run, original_a,
    pair_set, read_clean, read_trained, tuned_a,
)
from ragkit.labs.rerank_runs import candidates, ci_text
from ragkit.labs.transform_runs import PRICE_DAY, tally

METRICS = ("hit@1", "mrr@10", "recall@5")
NEED = """\
학습 기록이 없습니다: {key}
  uv sync --locked --group finetune 뒤에
  uv run python -m ragkit.labs.train_embed
  uv run python -m ragkit.labs.train_reranker
를 먼저 실행하세요(저장소에는 책의 실행 기록이 들어 있습니다)."""


def main() -> None:
    log = costs()
    setup = prepare(log)
    trained = read_trained()
    for key in ("e5-small-ft", "reranker-a-ft"):
        if key not in trained:
            sys.exit(NEED.format(key=key))
    base = setup.dense
    e5, _ = open_run(setup, E5_SMALL, "원 e5-small")
    e5_ft, _ = open_run(setup, E5_TUNED, "미세조정 e5-small")
    pool = candidates(setup)
    a = original_a(setup, pool)
    a_ft = tuned_a(setup, pool, device_of(trained["reranker-a-ft"]))
    print(f"[11장 미세조정 전후] 답 있음 "
          f"{sum(i.answerable for i in setup.items)}문항, 기준 = 벡터 검색"
          f"(2부 기본), 리랭커 후보 = 하이브리드 RRF 상위 {POOL}")
    table(base, [(e5, None, None), (e5_ft, e5, None),
                 (a.run, None, a.p95), (a_ft.run, a.run, a_ft.p95)])
    final = decide(base, e5_ft, a_ft)
    training(trained, pair_set(setup, log))
    print(f"  → 2부 최종: {final}")
    reference(setup, e5, a, pool)
    print_cost(log)


def device_of(record: dict) -> str:
    return "cpu" if record["device"].startswith("cpu") else "cuda"


def table(base, rows) -> None:
    print("| 칸 | Hit@1 | MRR@10 | Recall@5 | 효과 Hit@1 | 효과 MRR@10 "
          "| 채택 Hit@1 | 채택 MRR@10 | 추가 지연 p95 |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(row(base, None, base, 0.0))
    for run, origin, p95 in rows:
        print(row(run, origin, base, p95))
    print("  효과 = 원 모델 대비, 채택 = 2부 기본 대비 짝 차이"
          "(1,000번·시드 0). 지연은 이 장비 CPU")


def row(run, origin, base, p95) -> str:
    cells = [mean_ci(list(metric_values(run, m).values()))
             for m in METRICS]
    effect = diffs(origin, run) if origin is not None else ["-", "-"]
    chosen = diffs(base, run) if run is not base else ["-", "-"]
    wait = "-" if p95 is None else f"{p95:.2f}초"
    return (f"| {run.recipe.name} | " + " | ".join(cells + effect + chosen)
            + f" | {wait} |")


def diffs(a, b) -> list[str]:
    return [ci_text(paired_ci(a, b, m)) for m in ("hit@1", "mrr@10")]


def decide(base, e5_ft, a_ft) -> str:
    print("[판정] 결과 전에 정한 규칙(결정 6): 채택 = 2부 기본 대비 "
          "Hit@1·MRR@10 구간 아래 끝이 둘 다 0보다 큼")
    print(f"  리랭커는 추가 지연 p95 ≤ {BUDGET:.0f}초도. 효과(원 모델 "
          "대비)는 보고만")
    picked = []
    for run, p95 in ((e5_ft, None), (a_ft.run, a_ft.p95)):
        ok = adopt(base, run, p95)
        wait = "" if p95 is None else f", p95 {p95:.2f}초"
        print(f"  {run.recipe.name}: 채택 " + ", ".join(
            f"{n} {d}" for n, d in zip(("Hit@1", "MRR@10"),
                                       diffs(base, run)))
            + f"{wait} → {'넘음' if ok else '못 넘음'}")
        if ok:
            picked.append(run.recipe.name)
    if not picked:
        return "2부 기본 그대로(벡터 검색, 리랭커 없음)"
    return "2부 기본 + " + " + ".join(picked)


def training(trained: dict, ps) -> None:
    print("[학습] 같은 문서 청크 124개에서 만든 쌍(같은 문서에 맞춘 점수)")
    print("| 모델 | 학습 줄 | 학습 시간 | 장비 |")
    print("|---|---|---|---|")
    for key, name in (("e5-small-ft", "e5-small(세 짝)"),
                      ("reranker-a-ft", "리랭커 A(정답·네거티브)")):
        t = trained[key]
        print(f"| {name} | {t['examples']} | {t['seconds']:.0f}초 "
              f"| {t['device']} |")
    hit = trained["e5-small-ft"].get("train_hit")
    if hit:
        print(f"  학습 질문으로 찾기(외운 것, 판정에 안 씀): 청크 1위 "
              f"{hit[0]:.2f} → {hit[1]:.2f}")
    now, later = tally(ps.gen), tally(ps.gen, PRICE_DAY)
    embed = tally(ps.embed)
    print(f"  학습 쌍 합성 {now['calls']}회 ${now['usd']:.4f}"
          f"({PRICE_DAY}부터 ${later['usd']:.4f}) + 학습 질문 임베딩 "
          f"${embed['usd']:.4f}. 캐시 재생이면 $0")


def reference(setup, e5, a, pool) -> None:
    """결과를 본 뒤 고친 칸(작가 결정 11). 판정(adopt)에 넣지 않는다."""
    clean = read_clean()
    if not all(k in clean for k in ("e5-small-clean", "reranker-a-clean")):
        return  # --drop-shared로 학습하지 않았으면 찍지 않는다
    e5_c, _ = open_run(setup, E5_CLEAN, "미세조정 e5-small(거른 네거티브)")
    a_c = clean_a(setup, pool, device_of(clean["reranker-a-clean"]))
    t = clean["e5-small-clean"]
    print("[결과를 본 뒤 고친 칸(판정 밖, 참고)] 정답 청크와 줄을 공유한 "
          f"네거티브 {t['dropped']}개를 거르고(다음 후보로 바꿈 "
          f"{t['replaced']}, 뺌 {t['removed']}) 같은 설정으로 다시 학습")
    print("| 칸 | Hit@1 | MRR@10 | Recall@5 | 효과 Hit@1 | 효과 MRR@10 "
          "| 2부 기본 대비 Hit@1 | 2부 기본 대비 MRR@10 | 추가 지연 p95 |")
    print("|---|---|---|---|---|---|---|---|---|")
    base = setup.dense
    print(row(e5_c, e5, base, None))
    print(row(a_c.run, a.run, base, a_c.p95))
    for key, name in (("e5-small-clean", "e5-small"),
                      ("reranker-a-clean", "리랭커 A")):
        r = clean[key]
        print(f"  {name}: 학습 {r['examples']}줄 {r['seconds']:.0f}초"
              f"({r['device']})")
    print("  효과 = 원 모델 대비. 결과를 본 뒤 고친 칸이라 판정·2부 "
          "최종에 쓰지 않는다(위 판정 그대로)")


if __name__ == "__main__":
    main()
