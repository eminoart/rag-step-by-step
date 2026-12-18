"""차원을 3,072에서 768로 줄여도 검색이 같은지 본다(3장).

uv run python -m ragkit.labs.dims

gemini-embedding-2는 MRL로 학습해 벡터 앞부분만 써도 된다.
  API 768: output_dimensionality=768로 다시 임베딩
  잘라 쓰기: 3,072차원 벡터의 앞 768개만 남기고 정규화
기준은 cache/ch02-rag.jsonl, API 768은 cache/ch03-dim768.jsonl에서 재생된다.
"""

import numpy as np

from ragkit.config import LOG_DIR
from ragkit.cost import CostLog
from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME
from ragkit.labs.yardstick import (
    doc_matrix, load_chunks, print_row, query_matrix, rank,
)
from ragkit.llm import GeminiLLM
from ragkit.search import normalize

SMALL_DIM = 768
MILLION = 1_000_000


def memory_mb(dim: int, count: int = 100_000) -> float:
    """float32 벡터 count개의 크기(MB)."""
    return count * dim * 4 / MILLION


def main() -> None:
    costs = CostLog(LOG_DIR / "costs.jsonl")
    llm = cached_gemini(CACHE_NAME, costs=costs)
    small = cached_gemini(
        "ch03-dim768", GeminiLLM(embed_dim=SMALL_DIM), costs
    )
    chunks = load_chunks()
    questions = load_questions()
    with friendly_errors():
        docs = doc_matrix(llm, chunks)
        queries = query_matrix(llm, questions)
        docs_768 = doc_matrix(small, chunks)
        queries_768 = query_matrix(small, questions)
    cut_docs = normalize(docs[:, :SMALL_DIM])
    cut_queries = normalize(queries[:, :SMALL_DIM])

    lengths = np.linalg.norm(docs_768, axis=1)
    rows, dim = docs_768.shape
    print(f"[API 768] 청크 벡터 {rows}×{dim}, "
          f"길이 {lengths.min():.6f}~{lengths.max():.6f}")
    same = np.sum(normalize(docs_768) * cut_docs, axis=1)
    print(f"[API 768 대 잘라 쓰기] 같은 청크끼리 코사인 "
          f"{same.min():.6f}~{same.max():.6f}")

    base = rank(queries, docs)
    print("[상위 5개] 기준 = 3,072차원(2장)")
    print_row("3,072차원(기준)", questions, base, base, chunks)
    print_row("768차원, API", questions,
              rank(queries_768, docs_768), base, chunks)
    print_row("768차원, 앞부분 잘라 쓰기", questions,
              rank(cut_queries, cut_docs), base, chunks)
    print("[10만 개 저장 크기] "
          f"3,072차원 {memory_mb(3072):,.0f}MB, "
          f"768차원 {memory_mb(SMALL_DIM):,.0f}MB")
    print_cost(llm)


if __name__ == "__main__":
    main()
