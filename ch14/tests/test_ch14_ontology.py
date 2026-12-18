"""14장 온톨로지 절: 제약 검사·질의 단위 테스트와 실습 재생.
네트워크·키가 필요 없다(개념은 cache/ch14-concepts에서 재생).
"""

import pytest

from ragkit.graph import Concept, Edge, build_graph
from ragkit.labs import ontology_check
from ragkit.law_ontology import (
    LAWS, RELATIONS, Relation, article_triples, concept_violations,
    delegated_to, delegation_chains, edge_violations, law_titles,
    many_delegators, overlapping_pairs, passing_edges, quote_missing,
    schema_triples,
)
from ragkit.parse import Doc

from test_ch04_labs import ROOT, SKIP, copy_project, run

TEXTS = {
    "법:60": "연차 유급휴가의 분할 기준은 대통령령으로 정한다.",
    "법:64": "발급 기준은 대통령령으로 정한다.",
    "영:33": "법 제60조에 따른 휴가의 임금 지급일",
    "영:35": "법 제64조에 따른 서류는 고용노동부령으로 정한다.",
    "규칙:11": "영 제35조에 따른 서식",
}


def edge(source: str, target: str, kind: str = "위임") -> Edge:
    return Edge(source, target, kind, "제N조", "문장", target in TEXTS)


def small_graph(edges: list[Edge]):
    docs = [Doc(i, i, t, {}) for i, t in TEXTS.items()]
    return build_graph(docs, edges)


# ---- 온톨로지 정의

def test_law_classes_follow_graph_levels():
    assert [law.name for law in LAWS.values()] == \
        ["법률", "시행령", "시행규칙"]
    assert LAWS["영"].takes == "대통령령으로"
    assert set(RELATIONS) == {"참조", "위임", "준용", "다룸"}
    # 트리플 술어는 간선 방향(아래 → 위)대로 읽힌다
    assert RELATIONS["위임"].predicate == "위임받음"


def test_schema_triples():
    triples = schema_triples()
    assert ("시행령", "상위 법령", "법률") in triples
    assert ("시행규칙", "상위 법령", "시행령") in triples
    assert ("다룸", "치역", "개념") in triples
    assert len(triples) == 13


# ---- 강한 제약

def test_valid_delegation_passes():
    assert edge_violations(edge("영:33", "법:60"), TEXTS) == []
    assert edge_violations(edge("규칙:11", "영:35"), TEXTS) == []


def test_delegation_must_go_up():
    assert edge_violations(edge("법:60", "영:33"), TEXTS) == \
        ["단계 방향"]
    assert edge_violations(edge("영:33", "영:35"), TEXTS) == \
        ["단계 방향"]
    # 참조는 같은 단계도 된다
    assert edge_violations(edge("영:33", "영:35", "참조"), TEXTS) == []


def test_delegation_word_must_match_level():
    # 시행규칙은 '고용노동부령으로'를 가진 위 조문에서만 위임받는다
    assert edge_violations(edge("규칙:11", "법:64"), TEXTS) == \
        ["위임 문구 불일치"]


def test_delegation_from_top_level_does_not_crash(monkeypatch):
    # 법률은 받을 위가 없다(takes None). 단계 검사를 풀어도 오류 없이 잡는다
    loose = Relation(
        "위임", "조문", "조문", "같거나 위로", "위임받음", "")
    monkeypatch.setitem(RELATIONS, "위임", loose)
    assert edge_violations(edge("법:64", "법:60"), TEXTS) == \
        ["위임 문구 불일치"]


def test_missing_self_and_unknown_relation():
    assert edge_violations(edge("영:33", "법:999"), TEXTS) == \
        ["없는 조문"]
    assert edge_violations(edge("영:33", "영:33", "참조"), TEXTS) == \
        ["자기 자신으로"]
    assert edge_violations(edge("영:33", "법:60", "개념"), TEXTS) == \
        ["없는 관계"]


def test_passing_edges_drop_strong_violations():
    edges = [edge("영:33", "법:60"), edge("규칙:11", "법:64"),
             edge("법:60", "영:33")]
    assert passing_edges(edges, TEXTS) == [edges[0]]


def test_law_name_in_concept_slot():
    texts = {"영:18": "「임금채권보장법」 제7조에 따른 경우"}
    titles = law_titles(texts)
    assert "임금채권보장법" in titles
    bad = Concept("영:18", "임금채권보장법", "제7조에 따른 경우")
    ok = Concept("영:18", "지연이자", "제7조에 따른 경우")
    assert concept_violations(bad, texts, titles) == \
        ["치역: 개념 자리에 법령 이름"]
    assert concept_violations(ok, texts, titles) == []


# ---- 경고

def test_overlapping_kinds_is_a_warning():
    # 한 짝에 위임·준용이 함께 있어도 간선 하나하나는 강한 제약을 지킨다
    edges = [edge("영:33", "법:60"), edge("영:33", "법:60", "준용"),
             edge("영:35", "법:64")]
    assert overlapping_pairs(edges) == {("영:33", "법:60")}
    assert passing_edges(edges, TEXTS) == edges


def test_quote_missing_is_a_warning():
    texts = {"법:60": "연차 유급휴가를 주어야 한다."}
    assert quote_missing(Concept("법:60", "연차", "유급휴가를"), texts) \
        is False
    assert quote_missing(Concept("법:60", "연차", "유급 휴가를"), texts)


def test_many_delegators():
    edges = [edge("영:33", "법:60"), edge("영:33", "법:64"),
             edge("영:35", "법:64"), edge("영:35", "법:60", "참조")]
    assert many_delegators(edges) == {"영:33": ["법:60", "법:64"]}


# ---- 질의

def test_follow_delegation_down_only():
    graph = small_graph([edge("영:33", "법:60"),
                         edge("영:35", "법:64"),
                         edge("규칙:11", "영:35"),
                         edge("법:64", "법:60", "참조")])
    assert delegated_to(graph, "법:60") == ["영:33"]  # 참조는 빼고
    assert delegation_chains(graph) == [("법:64", "영:35", "규칙:11")]
    assert article_triples(graph, "법:60") == \
        [("법:60", "속함", "법률"), ("영:33", "위임받음", "법:60")]


# ---- 실습 재생

@pytest.fixture
def project(monkeypatch, tmp_path):
    copy_project(ROOT, tmp_path, ignore=SKIP)
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def test_ontology_check_replays(project, capsys, monkeypatch):
    out = run(ontology_check, capsys, monkeypatch)
    assert "[규칙 간선 327] 강한 제약 위반 6:" in out
    assert "단계 방향 0, 위임 문구 불일치 6\n" in out
    assert "준용 대상이 다른 법령·조문일 수 있음) 짝 2:" in out
    assert "(영:7의2, 위임받음, 법:60)" in out
    assert "아래 조문 13(위임 간선 53)" in out
    assert "[LLM 간선(다룸) 761] 강한 제약 위반 3" in out
    assert "근거 구절이 원문에 없음 103" in out
    assert "| 규칙 | 강한 제약 | 1 | 1 | 49 | 10 |" in out
    assert "| 규칙 | 경고(위 조문 둘 이상) | 11 | 9 | 39 | 2 |" in out
    assert "| LLM | 경고(근거 구절) | 10 | 1 | 40 | 22 |" in out
    assert "위임받은 아래 조문 2: 영:7의2, 영:33" in out
    assert "사슬 1: 법:64 → 영:35 → 규칙:11" in out
    assert "간선 6개를 빼고 다시: 법:64에서 위임받은 아래 조문 4 → 3" \
        "(빠짐: 규칙:11), 사슬 1 → 1" in out
    assert "API 0회" in out
