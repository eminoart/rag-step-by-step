"""임베딩 미세조정(부록 ① 3단계, --leak이면 5단계 실패 장면).

uv sync --locked --group finetune
uv run python -m ragkit.labs.train_embed
uv run python -m ragkit.labs.train_embed --leak

multilingual-e5-small을 (질문, 정답 청크, 하드 네거티브) 세 짝으로
대조 학습한다. 모델은 models/에 저장하고(커밋하지 않음), 76문항
벡터는 cache/ch11-open/에 남긴다. --leak은 평가 질문 67개를 학습
쌍에 일부러 섞는다(점수가 얼마나 부푸는지 보려는 칸, 쓰지 말 것).
--drop-shared는 정답과 줄을 공유하는 네거티브를 거르고 같은 설정으로
학습한다(작가 결정 11, 결과를 본 뒤 고친 칸, 판정 밖 참고). 모델·기록은
models/e5-small-clean/, cache/ch11-train-clean.json에 따로 둔다.
"""

import argparse
from pathlib import Path

from ragkit.embed import E5_SMALL
from ragkit.finetune.train import (
    BATCH, EMBED_EPOCHS, LEARNING_RATE, MAX_LENGTH, SEED, train_embedder,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs, mean_ci, metric_values
from ragkit.labs.keyword import paired_ci, prepare
from ragkit.labs.hard_negatives import dropped, print_dropped
from ragkit.labs.model_runs import (
    E5_CLEAN, E5_LEAKED, E5_TUNED, clean_negatives, examples,
    leaked_negatives, open_run, pair_negatives, pair_set, save_clean,
    save_trained, train_hit,
)
from ragkit.labs.rerank_runs import ci_text


def main() -> None:
    p = argparse.ArgumentParser(description="부록 ① 임베딩 미세조정")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--leak", action="store_true",
                      help="평가 질문을 학습 쌍에 일부러 섞는다(실패 장면)")
    mode.add_argument("--drop-shared", action="store_true",
                      help="정답과 줄을 공유하는 네거티브를 거른다(참고 칸)")
    args = p.parse_args()
    log = costs()
    setup = prepare(log)
    ps = pair_set(setup, log)
    found = pair_negatives(setup, ps)
    target, name, note = E5_TUNED, "미세조정 e5-small", ""
    record, extra = save_trained, {}
    if args.leak:
        found += leaked_negatives(setup)
        target, name = E5_LEAKED, "미세조정 e5-small(평가 질문 섞음)"
        note = " (평가 질문을 일부러 섞음)"
    if args.drop_shared:
        found, extra = drop_shared(setup, ps, found)
        target, name = E5_CLEAN, "미세조정 e5-small(거른 네거티브)"
        note, record = " (거른 네거티브, 판정 밖 참고)", save_clean
    rows = examples(setup, found)
    print(f"[학습] {E5_SMALL.name} ← 세 짝 {len(rows)}줄{note}")
    print(f"  에폭 {EMBED_EPOCHS}, 배치 {BATCH}, 학습률 {LEARNING_RATE}"
          f", 최대 길이 {MAX_LENGTH}, 시드 {SEED}")
    with friendly_errors():
        trained = train_embedder(E5_SMALL, rows, Path(target.name))
    print(f"  학습 {trained.seconds:.1f}초({trained.device}) → "
          f"{trained.folder}/")
    hits = [train_hit(m, setup, ps.kept) for m in (E5_SMALL, target)]
    print(f"  학습 질문 {len(ps.kept)}개로 찾기(외운 것, 판정에 안 씀): "
          f"청크 1위 {hits[0]:.2f} → {hits[1]:.2f}")
    record(target.key, trained, len(rows), train_hit=hits, **extra)
    base, _ = open_run(setup, E5_SMALL, "원 e5-small")
    new, _ = open_run(setup, target, name, fresh=True)
    compare(base, new)


def drop_shared(setup, ps, found) -> tuple[list, dict]:
    """정답과 줄을 공유하는 네거티브를 거른 목록과 거른 수 기록."""
    clean = clean_negatives(setup, ps)
    d = dropped(setup, found, clean)
    print_dropped(d)
    return clean, {"dropped": sum(d["dropped"].values()),
                   "replaced": sum(d["replaced"].values()),
                   "removed": d["removed"]}


def compare(base, new) -> None:
    print("| 칸 | Hit@1 | MRR@10 |")
    print("|---|---|---|")
    for run in (base, new):
        hit, mrr = (mean_ci(list(metric_values(run, m).values()))
                    for m in ("hit@1", "mrr@10"))
        print(f"| {run.recipe.name} | {hit} | {mrr} |")
    effect = [ci_text(paired_ci(base, new, m)) for m in ("hit@1", "mrr@10")]
    print(f"  효과(원 모델 대비 짝 차이): Hit@1 {effect[0]}, "
          f"MRR@10 {effect[1]}")


if __name__ == "__main__":
    main()
