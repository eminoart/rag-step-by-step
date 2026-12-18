"""리랭커 미세조정(부록 ① 4단계).

uv sync --locked --group finetune
uv run python -m ragkit.labs.train_reranker

9장 리랭커 A를 (질문, 조각, 1 또는 0)으로 이진 분류 학습한다.
정답 조각은 1, 하드 네거티브는 0이다. 모델은 models/에 저장하고
(커밋하지 않음), 9장과 같은 후보(하이브리드 RRF 상위 10)를 다시
고른 점수·시간을 cache/ch11-rerank.jsonl에 새로 쓴다.
--drop-shared는 정답과 줄을 공유하는 네거티브를 거르고 같은 설정으로
학습한다(작가 결정 11, 판정 밖 참고). 모델은 models/reranker-a-clean/,
점수는 cache/ch11-rerank-clean.jsonl, 기록은 ch11-train-clean.json.
"""

import argparse
from pathlib import Path

from ragkit.embed import device
from ragkit.finetune.train import (
    BATCH, LEARNING_RATE, MAX_LENGTH, RERANK_EPOCHS, SEED, train_reranker,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs
from ragkit.labs.keyword import prepare
from ragkit.labs.model_runs import (
    A_CLEAN, A_TUNED, CLEAN_RERANK_CACHE, RERANK_CACHE, clean_a, examples,
    original_a, pair_negatives, pair_set, save_clean, save_trained,
    tuned_a,
)
from ragkit.labs.rerank_runs import candidates
from ragkit.labs.train_embed import compare, drop_shared
from ragkit.rerank import SMALL


def main() -> None:
    p = argparse.ArgumentParser(description="부록 ① 리랭커 미세조정")
    p.add_argument("--drop-shared", action="store_true",
                   help="정답과 줄을 공유하는 네거티브를 거른다(참고 칸)")
    args = p.parse_args()
    log = costs()
    setup = prepare(log)
    ps = pair_set(setup, log)
    found = pair_negatives(setup, ps)
    target, key, cache, note = A_TUNED, "reranker-a-ft", RERANK_CACHE, ""
    record, extra, cell = save_trained, {}, tuned_a
    if args.drop_shared:
        found, extra = drop_shared(setup, ps, found)
        target, key, cache = A_CLEAN, "reranker-a-clean", CLEAN_RERANK_CACHE
        record, cell = save_clean, clean_a
        note = " (거른 네거티브, 판정 밖 참고)"
    rows = examples(setup, found)
    print(f"[학습] {SMALL.name} ← 정답 {len(rows)}줄 + 하드 네거티브 "
          f"{len(rows)}줄{note}")
    print(f"  에폭 {RERANK_EPOCHS}, 배치 {BATCH}, 학습률 {LEARNING_RATE}"
          f", 최대 길이 {MAX_LENGTH}, 시드 {SEED}")
    with friendly_errors():
        trained = train_reranker(SMALL, rows, Path(target.name))
    print(f"  학습 {trained.seconds:.1f}초({trained.device}) → "
          f"{trained.folder}/")
    record(key, trained, len(rows), **extra)
    cache.unlink(missing_ok=True)  # 새 모델 점수로 다시 쓴다
    pool = candidates(setup)
    base = original_a(setup, pool)
    new = cell(setup, pool, device())
    compare(base.run, new.run)
    print(f"  추가 지연 p95: 원 {base.p95:.2f}초 → 미세조정 "
          f"{new.p95:.2f}초({new.device})")


if __name__ == "__main__":
    main()
