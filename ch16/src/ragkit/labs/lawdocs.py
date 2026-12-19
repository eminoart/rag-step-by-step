"""14장 2단계 실습이 같이 쓰는 준비: 법령 청크·벡터, law-v1, 그래프, 칸.

기준선 = 3부 최종 칸을 법령에 그대로(버전 필터는 법령에 버전이 없어 끔):
벡터 검색(gemini-embedding-2 3,072차원) 전수, 상위 5개, 답 ③ 구조화
출력(gemini-3.5-flash-lite), 채점 judge-v2(정답성·충실도).
칸 목록·k·상한은 labs/graph_rules.py에 결과 전에 고정한 값을 쓴다.

캐시: 임베딩 ch14-embed(.jsonl.gz), 개념 ch14-concepts, 답 ch14-answers,
채점 ch14-judge. 지연 기록(실제로 불러 잰 트레이스)은 ch14-latency.
"""

import sys
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from ragkit.cache import CachedLLM
from ragkit.chunk import embed_chunks
from ragkit.config import CACHE_DIR
from ragkit.cost import CostLog
from ragkit.eval.evalset import (
    EVALSET_DIR, DocsChangedError, EvalItem, FrozenChangedError,
    check_docs, load_evalset,
)
from ragkit.eval.harness import question_matrix
from ragkit.graph import (
    Concept, build_graph, concept_config, concept_graph,
    extract_concepts, rule_edges,
)
from ragkit.labs import graph_rules as rules
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.fintech import costs
from ragkit.labs.keyword import N_FUSE
from ragkit.law import read_laws, split_articles
from ragkit.llm import GeminiLLM
from ragkit.pipeline import Hit
from ragkit.search import top_k
from ragkit.search.bm25 import BM25, tokenize
from ragkit.search.graph import Expand, graph_search
from ragkit.search.hybrid import rrf

NAME = "law-v1"
EMBED_CACHE = "ch14-embed"
CONCEPT_CACHE = "ch14-concepts"
ANSWER_CACHE = "ch14-answers"
JUDGE_CACHE = "ch14-judge"
RECORD = CACHE_DIR / "ch14-latency.jsonl"


@dataclass
class LawSetup:
    docs: list
    chunks: list
    vectors: np.ndarray  # 청크 벡터(길이 1)
    items: list[EvalItem]
    meta: dict
    queries: np.ndarray  # 질문 벡터(길이 1), items 차례
    log: CostLog
    graph: nx.DiGraph  # 규칙 그래프
    edges: list  # 규칙 간선(Edge)
    concepts: list[Concept] = field(default_factory=list)
    concept_graph: nx.DiGraph | None = None
    bm25: BM25 | None = None

    def titles(self) -> dict[str, str]:
        return {d.id: d.title for d in self.docs}


def embed_llm(log: CostLog) -> CachedLLM:
    return cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)


def open_law(docs: list) -> tuple[list[EvalItem], dict]:
    try:
        items, meta = load_evalset(NAME)
        check_docs(items, meta, docs)
    except FileNotFoundError:
        sys.exit(f"평가 세트를 찾지 못했습니다: {EVALSET_DIR}/{NAME}"
                 ".jsonl\n  1단계(labs.freeze_law)로 먼저 동결하세요.")
    except (FrozenChangedError, DocsChangedError) as e:
        sys.exit(str(e))
    return items, meta


def concept_llm(log: CostLog) -> CachedLLM:
    """개념 추출: 답변 모델(gemini-3.5-flash-lite) + JSON 스키마."""
    llm = GeminiLLM(gen_config=concept_config())
    return cached_gemini(CONCEPT_CACHE, llm, log)


def load_concepts(docs: list, log: CostLog) -> list[Concept]:
    llm = concept_llm(log)
    with friendly_errors():
        return [c for d in docs for c in extract_concepts(llm, d)]


def prepare(concepts: bool = True) -> LawSetup:
    log = costs()
    _, docs = read_laws()
    chunks = split_articles(docs)
    items, meta = open_law(docs)
    llm = embed_llm(log)
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        queries = question_matrix(llm, items)
    vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    edges, _ = rule_edges(docs)
    setup = LawSetup(docs, chunks, vectors, items, meta, queries, log,
                     build_graph(docs, edges), edges)
    if concepts:
        setup.concepts = load_concepts(docs, log)
        setup.concept_graph = concept_graph(concept_map(setup))
    return setup


def concept_map(setup: LawSetup) -> dict[str, list[str]]:
    out = {d.id: [] for d in setup.docs}
    for c in setup.concepts:
        out[c.article].append(c.name)
    return out


# ---- 칸 하나로 문항 하나 검색

def plan_of(cell: rules.Cell) -> Expand:
    return Expand(cell.hops, cell.edges, rules.START_K, cell.rerank,
                  rules.EXPAND_CAP, rules.NAIVE_MAX)


def dense_hits(setup: LawSetup, query: np.ndarray, k: int) -> list[Hit]:
    scores = setup.vectors @ query
    return [Hit(setup.chunks[n], float(scores[n]))
            for n in top_k(scores, k)]


def hybrid_hits(setup: LawSetup, query: np.ndarray, question: str,
                k: int) -> list[Hit]:
    """8장 하이브리드: 벡터 검색·BM25(품사 고르기) 상위 50을 RRF로."""
    if setup.bm25 is None:
        setup.bm25 = BM25([tokenize(c.text) for c in setup.chunks])
    scores = setup.vectors @ query
    dense = [(int(n), float(scores[n])) for n in top_k(scores, N_FUSE)]
    keyword = setup.bm25.search(tokenize(question), N_FUSE)
    return [Hit(setup.chunks[n], s) for n, s in rrf([dense, keyword])[:k]]


def search(setup: LawSetup, cell: rules.Cell, question: str,
           query: np.ndarray) -> tuple[list[Hit], list[str]]:
    """(답에 넣을 청크, 넓힌 조문). 그래프가 없는 칸은 넓힌 조문이 없다."""
    if cell.name == rules.BASELINE:
        return dense_hits(setup, query, rules.K), []
    if cell.name == rules.REFERENCE:
        return hybrid_hits(setup, query, question, rules.K), []
    graph = setup.graph
    if cell.edges == (rules.CONCEPT,):
        graph = setup.concept_graph
    return graph_search(query, setup.vectors, setup.chunks, graph,
                        plan_of(cell))


def evidence_ids(item: EvalItem) -> list[str]:
    return list(dict.fromkeys(e.doc_id for e in item.evidence))


def all_found(item: EvalItem, hits: list[Hit]) -> float:
    """근거 조문 전부 회수: 근거 조문이 모두 컨텍스트에 들어왔나(0/1)."""
    got = {h.chunk.doc_id for h in hits}
    return float(all(a in got for a in evidence_ids(item)))


def kind_of(item: EvalItem) -> str:
    return item.tags["type"]
