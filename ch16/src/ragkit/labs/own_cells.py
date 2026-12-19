"""16장 끝 '내 문서로 보고서 한 줄까지': 기준선과 바꾼 설정 하나.

기준선 = 2부 기본(조항 구조 500, 벡터 검색, gemini-embedding-2, 상위 10).
내 문서(.md·.txt)에는 버전 정보가 없어 '최신 버전만 검색'은 뺀다.
바꿀 설정은 책에서 잰 것 가운데 하나만 고른다(CHANGES).
검색 지표만 잰다(답·채점 없음). 그래서 드는 것은 임베딩 호출뿐이다.
"""

import math
from dataclasses import dataclass
from itertools import groupby

from ragkit.cache import CachedLLM, request_key
from ragkit.chunk import ChunkConfig, embed_chunks, split
from ragkit.config import EMBED_MODEL
from ragkit.cost import estimate_usd, load_prices
from ragkit.eval.bootstrap import Interval, paired_diff_ci
from ragkit.eval.evalset import EvalItem
from ragkit.eval.harness import K_MAX, question_matrix, score_rows
from ragkit.llm import Usage
from ragkit.parse import Doc
from ragkit.pipeline import BATCH_SIZE, Hit
from ragkit.search import top_k
from ragkit.search.bm25 import BM25, tokenize
from ragkit.search.hybrid import rrf

N_FUSE = 50  # 섞기 전 검색기마다 가져오는 후보 수(8장과 같음)
METRICS = ("hit@1", "mrr@10")  # 판정 지표(8·11장 규칙과 같음)
TOKENS_PER_CHAR = 0.72  # 임베딩 토큰 / 글자 수(7장 실측)


@dataclass(frozen=True)
class Cell:
    name: str
    chunks: ChunkConfig = ChunkConfig("structure")
    hybrid: bool = False  # 벡터 검색 + BM25(품사 고르기)를 RRF로 섞기


BASELINE = Cell("기준선(2부 기본)")
CHANGES = {
    "hybrid": Cell("하이브리드 RRF(8장)", hybrid=True),
    "chunk-800": Cell("청크 800자(7장)", ChunkConfig("structure", 800)),
    "chunk-300": Cell("청크 300자(7장)", ChunkConfig("structure", 300)),
}


def as_docs(docs) -> list[Doc]:
    """own_docs가 읽은 문서에 빈 메타데이터를 붙인다(청킹이 읽음)."""
    return [Doc(d.id, d.title, d.text, {}) for d in docs]


# ---- 부르기 전 미리 보기

def embed_requests(chunks, items) -> list[tuple[list[str], str]]:
    """실제로 보낼 임베딩 요청을 같은 묶음으로(문서마다 50개씩)."""
    requests = []
    for _, group in groupby(chunks, key=lambda c: c.doc_id):
        texts = [c.text for c in group]
        for i in range(0, len(texts), BATCH_SIZE):
            requests.append((texts[i:i + BATCH_SIZE], "document"))
    return requests + [([item.question], "query") for item in items]


def is_cached(llm: CachedLLM, texts: list[str], task: str) -> bool:
    """CachedLLM.embed와 같은 키로 캐시에 있는지 본다."""
    request = {"kind": "embed", "model": llm.embed_model,
               "dim": llm.embed_dim,
               "texts": [llm.embed_text(t, task) for t in texts]}
    return request_key(request) in llm.records


@dataclass(frozen=True)
class Estimate:
    calls: int  # 새로 부를 임베딩 요청
    cached: int
    tokens: int
    usd: float


def estimate(llm: CachedLLM, requests) -> Estimate:
    """같은 요청은 한 번만 센다. 토큰은 글자 수로 어림한다."""
    unique = {tuple(texts): task for texts, task in requests}
    new = [texts for texts, task in unique.items()
           if not is_cached(llm, list(texts), task)]
    chars = sum(len(t) for texts in new for t in texts)
    tokens = math.ceil(chars * TOKENS_PER_CHAR)
    usd = estimate_usd(EMBED_MODEL, Usage(tokens), load_prices())
    return Estimate(len(new), len(unique) - len(new), tokens, usd)


# ---- 한 칸 돌리기: 청크 → 임베딩 → 검색 → 지표

def make_chunks(cell: Cell, docs: list[Doc]) -> list:
    return split(docs, cell.chunks)


def ranked_hits(cell: Cell, chunks, vectors, queries,
                items: list[EvalItem]) -> list[list[Hit]]:
    """문항마다 상위 10개. 하이브리드면 두 검색기 후보를 섞는다."""
    index = None
    if cell.hybrid:
        index = BM25([tokenize(c.text) for c in chunks])
    results = []
    for item, query in zip(items, queries):
        scores = vectors @ query
        dense = [(int(n), float(scores[n]))
                 for n in top_k(scores, N_FUSE)]
        if index is not None:
            keyword = index.search(tokenize(item.question), N_FUSE)
            dense = rrf([dense, keyword])
        results.append([Hit(chunks[n], s) for n, s in dense[:K_MAX]])
    return results


def run_cell(cell: Cell, llm, docs: list[Doc],
             items: list[EvalItem]) -> tuple[list, list[dict]]:
    """(청크, 문항별 지표 줄). 답 있는 문항만 넣는다."""
    chunks = make_chunks(cell, docs)
    vectors = embed_chunks(llm, chunks)
    queries = question_matrix(llm, items)
    rankings = ranked_hits(cell, chunks, vectors, queries, items)
    return chunks, score_rows(items, rankings, chunks)


# ---- 판정: 짝 차이 구간 아래 끝이 둘 다 0보다 크면 바꾼다

def paired(base: list[dict], new: list[dict]) -> dict[str, Interval]:
    """같은 문항끼리 짝지은 차이(new − base) 구간, 지표마다."""
    return {m: paired_diff_ci([r["scores"][m] for r in base],
                              [r["scores"][m] for r in new])
            for m in METRICS}


def adopt(diffs: dict[str, Interval]) -> bool:
    return all(ci.low > 0 for ci in diffs.values())
