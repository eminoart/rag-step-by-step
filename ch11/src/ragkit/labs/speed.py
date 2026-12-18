"""전수 검색이 문서 수에 따라 얼마나 느려지는지 잰다(3장).

uv run python -m ragkit.labs.speed
uv run python -m ragkit.labs.speed --sizes 1000 10000 --repeat 5

가짜 벡터(정규 분포, 768차원, 길이 1)로 질문 하나의 시간을 잰다.
키도 API도 필요 없다. 숫자는 CPU와 BLAS 스레드 수에 따라 달라진다.
"""

import argparse
import os
import statistics
import time

import numpy as np

from ragkit.labs.baseline import pad
from ragkit.search import normalize, top_k

THREAD_VARS = ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"]


def median_ms(fn, repeat: int) -> float:
    """fn을 repeat번 돌린 시간의 중앙값(밀리초)."""
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times) * 1000


def right(text: str, width: int) -> str:
    """오른쪽 정렬(한글은 두 칸으로 센다)."""
    spaces = len(pad(text, width)) - len(text)
    return " " * spaces + text


def fake_vectors(rng, count: int, dim: int) -> np.ndarray:
    vectors = rng.standard_normal((count, dim), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)  # 제자리
    return vectors


def print_env() -> None:
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    print(f"[환경] CPU {os.cpu_count()}개, numpy {np.__version__}, "
          f"BLAS {blas['name']} {blas['version']}")
    threads = ", ".join(
        f"{name}={os.environ.get(name, '(없음)')}" for name in THREAD_VARS
    )
    print(f"[스레드] {threads}")


def main() -> None:
    parser = argparse.ArgumentParser(description="전수 검색 시간")
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--sizes", type=int, nargs="+",
                        default=[1_000, 10_000, 100_000])
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    print_env()
    rng = np.random.default_rng(0)
    print(f"[측정] {args.dim}차원, 질문 1개, 상위 {args.k}개, "
          f"{args.repeat}번 중앙값(ms)")
    heads = [("벡터 수", 9), ("크기 MB", 10), ("내적", 10),
             ("top_k", 10), ("전체 정렬", 12)]
    print("  " + "".join(right(text, width) for text, width in heads))
    for count in args.sizes:
        matrix = fake_vectors(rng, count, args.dim)
        query = normalize(rng.standard_normal(args.dim, dtype=np.float32))
        scores = matrix @ query
        # argpartition+정렬과 전체 정렬이 같은 답인지 먼저 확인
        full = np.argsort(-scores)[:args.k]
        assert list(top_k(scores, args.k)) == list(full)
        dot = median_ms(lambda: matrix @ query, args.repeat)
        part = median_ms(lambda: top_k(scores, args.k), args.repeat)
        sort = median_ms(lambda: np.argsort(-scores)[:args.k], args.repeat)
        print(f"  {count:>9,}{matrix.nbytes / 1e6:>10.1f}{dot:>10.3f}"
              f"{part:>10.3f}{sort:>12.3f}")


if __name__ == "__main__":
    main()
