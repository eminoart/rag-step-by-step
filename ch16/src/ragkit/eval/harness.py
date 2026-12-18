"""검색 하네스(4장): 평가 세트의 문항마다 검색하고 지표를 매긴다.

뒤 장은 질문 벡터·청크 벡터·청크 목록만 바꿔 같은 함수로 잰다.
답 없는 문항은 정답 구간이 없어 검색 지표에서 뺀다(6장 거절 정확도).
"""

import numpy as np

from ragkit.eval.evalset import EvalItem
from ragkit.eval.retrieval_metrics import MIN_COVER, score_item
from ragkit.index import index_meta
from ragkit.llm import LLM, EmbedTask
from ragkit.pipeline import Chunk, Hit, PipelineConfig, embed_texts
from ragkit.search import dense_search, normalize

K_MAX = 10  # 문항마다 상위 10개까지 남긴다(MRR@10·nDCG@10)
KS = tuple(range(1, K_MAX + 1))  # Recall@1~10을 모두 남긴다(k 고르기)


def answerable(items: list[EvalItem]) -> list[EvalItem]:
    return [item for item in items if item.answerable]


def question_matrix(
    llm: LLM, items: list[EvalItem], task: EmbedTask = "query"
) -> np.ndarray:
    """질문 벡터(길이 1). 2장처럼 한 문장씩 보내 앞 장 캐시를 쓴다."""
    rows = [embed_texts(llm, [i.question], task)[0] for i in items]
    return normalize(np.array(rows))


def retrieve(
    queries: np.ndarray, doc_vectors: np.ndarray, chunks: list[Chunk],
    k: int = K_MAX,
) -> list[list[Hit]]:
    """질문마다 상위 k개 청크(doc_vectors는 길이 1)."""
    results = []
    for query in queries:
        rows, scores = dense_search(query, doc_vectors, k)
        results.append([Hit(chunks[r], float(s))
                        for r, s in zip(rows, scores)])
    return results


def score_rows(
    items: list[EvalItem], rankings: list[list[Hit]], chunks: list[Chunk],
    min_cover: float = MIN_COVER,
) -> list[dict]:
    """문항마다 태그·검색 결과·지표 한 줄(실행 기록에 그대로 남김)."""
    rows = []
    for item, hits in zip(items, rankings):
        ranked = [hit.chunk for hit in hits]
        scores = score_item(ranked, item.evidence, chunks, KS, min_cover)
        rows.append({
            "id": item.id, "type": item.tags["type"],
            "style": item.tags["style"], "source": item.tags["source"],
            "ranked": [_hit_row(h) for h in hits],
            "scores": {k: round(v, 4) for k, v in scores.items()},
        })
    return rows


def _hit_row(hit: Hit) -> dict:
    c = hit.chunk
    return {"doc_id": c.doc_id, "start": c.start, "end": c.end,
            "score": round(hit.score, 4)}


def run_config(
    llm: LLM, config: PipelineConfig, min_cover: float = MIN_COVER
) -> dict:
    """무엇으로 잰 점수인가: 임베딩 모델·차원·접두어·청크 설정."""
    return index_meta(llm, config) | {"min_cover": min_cover}
