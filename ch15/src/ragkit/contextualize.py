"""청크에 문맥 붙이기(10장, 컨텍스트 검색).

청크 하나만 보면 어느 문서의 어느 부분인지 모를 때가 있다.
문서 전체와 청크를 LLM에 함께 보여 주고 "이 조각이 어느 문서의
어느 부분인지" 한두 문장을 받아 청크 앞에 붙인 뒤 다시 임베딩한다.
LLM 호출은 색인 때 청크마다 한 번이고, 질문할 때는 늘지 않는다.

벡터 검색 색인만 다시 만든다(BM25 쪽 문맥 칸은 두지 않는다).
답을 만들 때는 원래 청크 글을 그대로 쓴다(검색 순서만 바뀐다).
답은 cache/ch10-context.jsonl, 벡터는 cache/ch10-embed.jsonl.gz.
"""

from itertools import groupby

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.chunk import embed_by_doc

SYSTEM = ("너는 은행 문서 검색을 돕는다. 문서에서 떼어 낸 조각이 "
          "어느 문서의 어느 부분인지 짧게 설명한다.")


def build_prompt(doc_text: str, chunk_text: str) -> str:
    """문서 전체를 앞에, 청크를 뒤에(같은 문서끼리 앞부분이 같다)."""
    return (f"<문서>\n{doc_text}\n</문서>\n\n"
            f"위 문서에서 떼어 낸 조각입니다.\n<조각>\n{chunk_text}\n"
            "</조각>\n\n검색이 잘되도록 이 조각이 어느 문서의 어느 "
            "부분인지 한두 문장으로 쓰세요. 그 문장만 쓰세요.")


def contexts(llm: CachedLLM, docs: dict, chunks: list) -> list[str]:
    """청크마다 문맥 한두 문장(캐시에 있으면 부르지 않는다)."""
    out = []
    for chunk in chunks:
        prompt = build_prompt(docs[chunk.doc_id].text, chunk.text)
        reply = llm.generate(prompt, system=SYSTEM)
        out.append(" ".join(reply.text.split()))  # 줄바꿈을 한 줄로
    return out


def with_context(context: str, text: str) -> str:
    """문맥 문장을 청크 앞에 붙인 글(임베딩에만 쓴다)."""
    return f"{context}\n{text}"


def embed_with_context(llm: CachedLLM, chunks: list,
                       added: list[str]) -> np.ndarray:
    """문맥을 붙인 글을 문서마다 묶어 임베딩(7장 embed_chunks와 같음)."""
    texts = [with_context(c, ch.text) for c, ch in zip(added, chunks)]
    pairs = zip(chunks, texts)
    groups = groupby(pairs, key=lambda p: p[0].doc_id)
    rows = [embed_by_doc(llm, [t for _, t in group])
            for _, group in groups]
    return np.concatenate(rows)
