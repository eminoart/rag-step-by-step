"""14장 단위 테스트(2단계): 인용 정규식, 간선 종류, 그래프 넓히기,
개념 그래프, 약관 조문 나누기. 네트워크·키가 필요 없다.
"""

import hashlib
import json
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from ragkit.chunk import Chunk
from ragkit.graph import (
    Edge, build_graph, concept_graph, edge_kind, extract_concepts,
    hops_between, mentions, rule_edges, spans,
)
from ragkit.labs.f125_graph import sections, terms_graph
from ragkit.law import read_laws
from ragkit.llm import Generation, Usage
from ragkit.parse import Doc
from ragkit.search.graph import Expand, expand, graph_search, neighbors

ROOT = Path(__file__).parents[1]
RULES_SHA = ("483b1dcb33485237ab209175e56141d4c206a890"
             "fabb76a96091102803b144f3")


def ids(text: str, own: str = "영") -> list[str]:
    found = spans(text, mentions(text, own))
    return [f"{m.prefix}:{m.main}" + (f"의{m.branch}" if m.branch else "")
            for m in found]


def test_graph_rules_file_unchanged():
    data = (ROOT / "src/ragkit/labs/graph_rules.py").read_bytes()
    assert hashlib.sha256(data).hexdigest() == RULES_SHA


# ---- 인용 정규식

def test_prefix_carries_through_a_list():
    assert ids("법 제23조·제24조 및 제25조제1항에 따른") == \
        ["법:23", "법:24", "법:25"]


def test_bare_article_is_own_law():
    assert ids("제7조에 따른 서류") == ["영:7"]
    assert ids("이 영 제5조와 법 제2조", "영") == ["영:5", "법:2"]


def test_same_article_and_paragraph_details_keep_the_chain():
    text = ("법 제51조제2항, 제51조의2제1항, 같은 조 제2항 단서, "
            "제52조제1항, 제58조제2항ㆍ제3항, 제59조제1항")
    assert ids(text) == ["법:51", "법:51의2", "법:51의2", "법:52",
                         "법:58", "법:59"]


def test_range_adds_articles_between():
    assert ids("제109조부터 제111조까지", "법") == \
        ["법:109", "법:111", "법:110"]


def test_named_laws():
    text = '「근로기준법」(이하 "법"이라 한다) 제19조제2항에 따라'
    assert ids(text, "규칙") == ["법:19"]
    other = mentions("「민법」 제2조 및 제3조", "법")
    assert [m.prefix for m in other] == [None, None]


# ---- 간선 종류

def test_edge_kinds():
    texts = {"법:60": "대통령령으로 정하는 바에 따라", "법:2": "정의",
             "영:5": "고용노동부령으로 정한다", "영:9": ""}
    assert edge_kind("영:1", "법:60", "법 제60조에 따른", texts) == "위임"
    assert edge_kind("영:1", "법:2", "법 제2조에 따른", texts) == "참조"
    assert edge_kind("규칙:1", "영:5", "영 제5조", texts) == "위임"
    assert edge_kind("영:1", "법:60", "법 제60조를 준용한다.",
                     texts) == "준용"
    assert edge_kind("법:3", "법:60", "제60조에 따른", texts) == "참조"


def test_rule_graph_on_real_laws():
    docs = read_laws(ROOT / "data/law-kr")[1]
    edges, skipped = rule_edges(docs)
    graph = build_graph(docs, edges)
    assert len(edges) == 327 and graph.number_of_edges() == 325
    assert all(e.exists for e in edges)
    assert skipped["다른 법령(데이터 밖)"] == 78
    assert {"위임"} <= graph["영:33"]["법:60"]["kinds"]


# ---- 넓히기

@pytest.fixture
def small():
    docs = [Doc(i, i, "", {"prefix": i.split(":")[0]})
            for i in ("법:1", "법:2", "영:1", "영:2", "규칙:1")]
    edges = [Edge("영:1", "법:1", "위임", "", ""),
             Edge("법:1", "법:2", "참조", "", ""),
             Edge("영:2", "법:1", "준용", "", ""),
             Edge("규칙:1", "법:2", "참조", "", "")]
    return build_graph(docs, edges)


def test_neighbors_both_ways_in_kind_order(small):
    kinds = ("참조", "위임", "준용")
    assert neighbors(small, "법:1", kinds) == ["법:2", "영:1", "영:2"]
    assert neighbors(small, "법:1", ("참조", "위임")) == ["법:2", "영:1"]


def test_expand_by_hops(small):
    kinds = ("참조", "위임", "준용")
    assert expand(small, ["영:1"], 1, kinds) == ["법:1"]
    assert expand(small, ["영:1"], 2, kinds) == ["법:1", "법:2", "영:2"]
    assert hops_between(small, "영:1", "규칙:1") is None  # 3홉
    assert hops_between(small, "영:1", "법:2") == 2


def chunks_and_vectors():
    names = ["법:1", "법:2", "법:2", "영:1", "영:2", "규칙:1"]
    chunks = [Chunk(n, 0, 1, n, {}) for n in names]
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(len(chunks), 4))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return chunks, vectors


def test_graph_search_naive_and_rerank(small):
    chunks, vectors = chunks_and_vectors()
    query = vectors[3]  # 영:1 청크가 1위
    naive = Expand(2, ("참조", "위임", "준용"), 1, False, 1, 15)
    hits, grown = graph_search(query, vectors, chunks, small, naive)
    assert hits[0].chunk.doc_id == "영:1"
    assert grown == ["법:1", "법:2", "영:2"]
    assert [h.chunk.doc_id for h in hits[1:]] == \
        ["법:1", "법:2", "법:2", "영:2"]
    fixed = Expand(2, ("참조", "위임"), 1, True, 1, 15)
    hits, _ = graph_search(query, vectors, chunks, small, fixed)
    assert len(hits) == 2


# ---- LLM 개념 그래프

class FakeLLM:
    def generate(self, prompt, *, system=None, attempt=0):
        text = json.dumps({"concepts": [
            {"name": "연차 유급 휴가", "quote": "연차 유급휴가"},
            {"name": " ", "quote": ""}]}, ensure_ascii=False)
        return Generation(text, "fake", Usage(1, 1), "STOP", "fake")


def test_extract_concepts_strips_spaces_and_blanks():
    doc = Doc("법:60", "제60조", "연차 유급휴가를 준다", {})
    found = extract_concepts(FakeLLM(), doc)
    assert [(c.name, c.quote) for c in found] == \
        [("연차유급휴가", "연차 유급휴가")]


def test_concept_graph_links_articles_sharing_a_concept():
    g = concept_graph({"법:1": ["통상임금"], "법:2": ["통상임금", "휴일"],
                       "영:1": ["휴일"], "영:2": []})
    assert g.has_edge("법:1", "법:2") and g.has_edge("법:2", "법:1")
    assert not g.has_edge("법:1", "영:1")
    assert g.out_degree("영:2") == 0
    assert isinstance(g, nx.DiGraph)


# ---- f125: 약관 청크를 조문으로 나눠 같은 정규식으로

def test_terms_sections_and_edges():
    text = ("## 제6조 (중도해지)\n\n만기 전에 해지하면 「수신거래 기본약관」 "
            "제11조 제2항의 이율을 준다.\n\n## 제7조 (해지)\n\n제6조와 같다.")
    assert [u for u, _ in sections("spc-05", text)] == \
        ["spc-05:6", "spc-05:7"]

    class D:
        def __init__(self, title):
            self.title = title

    chunks = [Chunk("spc-05", 0, 1, text, {}),
              Chunk("ter-02", 0, 1, "## 제11조 (중도해지)\n\n② 이율", {})]
    docs = {"spc-05": D("여울 26주적금 특약"), "ter-02": D("수신거래 기본약관")}
    graph, units = terms_graph(chunks, docs)
    assert units == [["spc-05:6", "spc-05:7"], ["ter-02:11"]]
    assert graph.has_edge("spc-05:6", "ter-02:11")
    assert graph.has_edge("spc-05:7", "spc-05:6")
