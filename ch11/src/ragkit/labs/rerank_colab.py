"""큰 리랭커 B를 코랩 GPU 한 칸에서(9장 비교 칸).

코랩(런타임 GPU)에서 notebooks/ch09_reranker_colab.ipynb로 실행한다.
python -m ragkit.labs.rerank_colab

리랭커 B(bge-reranker-v2-m3)로 후보 10·20·50을 GPU에서 다시 고르고
점수·지연을 찍는다. 같은 런타임의 CPU로도 후보 20을 앞 10문항만 잰다
(코랩 CPU는 2코어라 76문항 전부는 오래 걸린다). 결과는
cache/ch09-rerank-colab.jsonl에 남는다(로컬 캐시와 따로).
"""

import argparse
import sys
from pathlib import Path

from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import costs, mean_ci, metric_values
from ragkit.labs.keyword import prepare
from ragkit.labs.rerank_runs import POOLS, candidates, rerank_cell
from ragkit.rerank import INSTALL_HELP, LARGE, Reranker

COLAB_CACHE = Path("cache/ch09-rerank-colab.jsonl")
CPU_POOL = 20


def main() -> None:
    p = argparse.ArgumentParser(description="9장 리랭커 B 코랩 칸")
    p.add_argument("--device", default="cuda", help="cuda 또는 cpu")
    p.add_argument("--cpu-questions", type=int, default=10)
    args = p.parse_args()
    check_device(args.device)
    setup = prepare(costs())
    pool = candidates(setup)
    gpu = Reranker(LARGE, COLAB_CACHE, device=args.device)
    with friendly_errors():
        cells = [rerank_cell(setup, pool, gpu, n, f"B 후보 {n}")
                 for n in POOLS]
        setup.items = setup.items[:args.cpu_questions]
        cpu = Reranker(LARGE, COLAB_CACHE, device="cpu")
        cpu_cell = rerank_cell(setup, pool, cpu, CPU_POOL,
                               f"B 후보 {CPU_POOL}")
    if gpu.load_seconds is not None:
        print(f"[불러오기] {gpu.load_seconds}초(내려받기 포함)")
    print("| 칸 | 장비 | Hit@1 | MRR@10 | p50 | p95 |")
    print("|---|---|---|---|---|---|")
    for c in cells:
        hit, mrr = (mean_ci(list(metric_values(c.run, m).values()))
                    for m in ("hit@1", "mrr@10"))
        print(f"| {c.name} | {c.device} | {hit} | {mrr} "
              f"| {c.p50:.2f} | {c.p95:.2f} |")
    print(f"| {cpu_cell.name}(앞 {len(cpu_cell.seconds)}문항) | "
          f"{cpu_cell.device} | - | - | {cpu_cell.p50:.2f} "
          f"| {cpu_cell.p95:.2f} |")


def check_device(device: str) -> None:
    if device != "cuda":
        return
    try:
        import torch
    except ImportError:
        sys.exit(INSTALL_HELP)
    if not torch.cuda.is_available():
        sys.exit("GPU를 찾지 못했습니다. 코랩 메뉴 런타임 → 런타임 유형 "
                 "변경에서 GPU를 고른 뒤 다시 실행하세요.")


if __name__ == "__main__":
    main()
