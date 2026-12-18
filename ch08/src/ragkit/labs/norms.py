"""Gemini 임베딩 벡터의 길이를 잰다(3장).

uv run python -m ragkit.labs.norms

2장 색인과 같은 요청이라 키 없이 cache/ch02-rag.jsonl에서 재생된다.
gemini-embedding-2의 3,072차원 벡터는 길이 1로 나온다(공식 문서).
"""

import numpy as np

from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME
from ragkit.labs.yardstick import doc_matrix, load_chunks, query_matrix


def print_lengths(name: str, vectors: np.ndarray) -> None:
    lengths = np.linalg.norm(vectors, axis=1)
    print(f"  {name}: {vectors.shape[0]}×{vectors.shape[1]}, "
          f"길이 최소 {lengths.min():.6f}, 최대 {lengths.max():.6f}")


def main() -> None:
    llm = cached_gemini(CACHE_NAME)
    chunks = load_chunks()
    with friendly_errors():
        docs = doc_matrix(llm, chunks)
        queries = query_matrix(llm, load_questions())
    print(f"[모델] {llm.embed_model}, {llm.embed_dim}차원")
    print("[길이] API가 준 벡터 그대로")
    print_lengths("청크(문서용)", docs)
    print_lengths("질문(질의용)", queries)
    print(f"[저장 크기] float32 청크 벡터 {docs.nbytes:,}바이트 "
          f"(벡터 하나 {docs.itemsize * docs.shape[1]:,}바이트)")
    print_cost(llm)


if __name__ == "__main__":
    main()
