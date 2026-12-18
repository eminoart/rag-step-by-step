"""3장 실험의 잣대: 2장 질문 10개로 검색 결과 두 가지를 센다.

- 정답 문서: 정답 문서가 상위 5개에 하나라도 든 문항 수(답 있는 9문항)
- 겹침: 기준 상위 5개와 같은 청크가 평균 몇 개인가(5면 똑같다)

평가 지표(Recall@k 등)는 4장에서 만든다. 여기서는 이 두 숫자만 본다.
"""

import numpy as np

from ragkit.labs.baseline import pad
from ragkit.labs.rag import POLICY_DIR
from ragkit.llm import LLM, EmbedTask
from ragkit.pipeline import (
    Chunk, PipelineConfig, embed_texts, read_docs, split_chunks,
)
from ragkit.search import top_k

K = 5


def load_chunks() -> list[Chunk]:
    """2장과 같은 청크 71개."""
    return split_chunks(read_docs(POLICY_DIR), PipelineConfig())


def doc_matrix(llm: LLM, chunks: list[Chunk]) -> np.ndarray:
    """청크 벡터(API가 준 그대로, 정규화하지 않음)."""
    return embed_texts(llm, [c.text for c in chunks], "document")


def query_matrix(
    llm: LLM, questions: list[dict], task: EmbedTask = "query"
) -> np.ndarray:
    """질문 벡터. 2장처럼 한 문장씩 보내 2장 캐시를 그대로 쓴다."""
    rows = [embed_texts(llm, [q["question"]], task)[0] for q in questions]
    return np.array(rows)


def rank(queries: np.ndarray, docs: np.ndarray) -> list[np.ndarray]:
    """질문마다 내적이 큰 청크 K개의 위치."""
    scores = queries @ docs.T  # (질문 수, 청크 수)
    return [top_k(row, K) for row in scores]


def found(questions, rankings, chunks) -> tuple[int, int]:
    """정답 문서가 상위 K개에 든 문항 수와 답 있는 문항 수."""
    answerable = [n for n, q in enumerate(questions) if q["docs"]]
    hits = sum(
        any(chunks[i].doc_id in questions[n]["docs"] for i in rankings[n])
        for n in answerable
    )
    return hits, len(answerable)


def missed(questions, rankings, chunks) -> list[str]:
    """정답 문서가 상위 K개에 없는 문항 id."""
    return [
        q["id"] for q, best in zip(questions, rankings)
        if q["docs"]
        and not any(chunks[i].doc_id in q["docs"] for i in best)
    ]


def overlap(rankings, base) -> float:
    """기준과 겹치는 청크 수의 평균."""
    same = [len(set(a) & set(b)) for a, b in zip(rankings, base)]
    return sum(same) / len(same)


def print_row(name, questions, rankings, base, chunks) -> None:
    """한 줄 요약. 정답 문서가 빠진 문항이 있으면 다음 줄에."""
    hit, total = found(questions, rankings, chunks)
    print(f"  {pad(name, 28)}정답 문서 {hit} / {total}   "
          f"겹침 {overlap(rankings, base):.1f} / {K}")
    lost = missed(questions, rankings, chunks)
    if lost:
        print(f"  {'':28}빠진 문항 {', '.join(lost)}")
