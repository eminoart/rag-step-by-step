"""v0 파이프라인으로 질문 하나에 답한다(2장).

uv run python -m ragkit.labs.rag "내일 반차 써도 돼요?"

문서 36개를 읽어 청크로 자르고 임베딩해 색인(index/)을 만든 뒤,
질문과 가까운 청크 5개를 찍고 그 청크로 답을 받는다.
"""

import argparse
from pathlib import Path

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.index import index_meta, save_index
from ragkit.labs.common import (
    cached_gemini, friendly_errors, print_cost, require_dir,
)
from ragkit.pipeline import (
    Chunk, Hit, PipelineConfig, answer, embed_chunks, read_docs, search,
    split_chunks,
)

POLICY_DIR = Path("data/policy")
INDEX_PATH = Path("index/ch02-v0")  # .npy와 .jsonl이 생긴다
CACHE_NAME = "ch02-rag"  # labs.baseline도 같은 캐시를 쓴다


def build_index(
    llm: CachedLLM, config: PipelineConfig
) -> tuple[np.ndarray, list[Chunk]]:
    """읽기 → 청크 → 임베딩, 그리고 색인 파일 저장."""
    docs = read_docs(require_dir(POLICY_DIR))
    chunks = split_chunks(docs, config)
    vectors = embed_chunks(llm, chunks)
    save_index(INDEX_PATH, vectors, chunks, index_meta(llm, config))
    print(f"[색인] 문서 {len(docs)}개 → 청크 {len(chunks)}개, "
          f"벡터 {vectors.shape[0]}×{vectors.shape[1]}")
    return vectors, chunks


def print_hits(hits: list[Hit]) -> None:
    print(f"[검색] 상위 {len(hits)}개")
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        head = " ".join(c.text.split())[:24]  # 한 줄로 앞부분만
        print(f"  {n}. {c.doc_id} {c.start:>4}–{c.end:<4} "
              f"{hit.score:.3f}  {head}…")


def main() -> None:
    parser = argparse.ArgumentParser(description="v0로 질문 하나")
    parser.add_argument("question")
    args = parser.parse_args()

    config = PipelineConfig()
    llm = cached_gemini(CACHE_NAME)
    with friendly_errors():
        vectors, chunks = build_index(llm, config)
        hits = search(llm, args.question, vectors, chunks, config.top_k)
        result = answer(llm, args.question, hits)
    print_hits(hits)
    print("[답]")
    for line in result.text.strip().splitlines():
        print(f"    {line}")
    print_cost(llm)


if __name__ == "__main__":
    main()
