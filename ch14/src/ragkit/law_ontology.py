"""법령 그래프의 가벼운 온톨로지(14장 온톨로지 절, 추론 없이 스키마와
검사 규칙만).

온톨로지는 그래프에 무엇이 마디가 되고(클래스), 무엇이 간선이 되며
(관계), 관계마다 어느 클래스에서 어느 클래스로 가는지(정의역·치역)와
지켜야 할 규칙(제약)을 적은 약속이다. OWL·RDF 도구 없이 파이썬
상수와 함수로 적는다.

클래스
  법령 문서  법률(법) · 시행령(영) · 시행규칙(규칙), 위 → 아래
  조문       법령 문서 하나에 속한다('법:60')
  개념       LLM 개념 그래프의 마디('연차유급휴가')
관계(간선 방향은 graph.py와 같다: 인용하는 조문 → 인용된 조문)
  참조 · 위임 · 준용  조문 → 조문
  다룸               조문 → 개념(LLM이 뽑은 것)
  위임 자체는 위 법령이 아래 법령에 맡기는 것이라 위임 간선은
  받는 아래 조문 → 맡긴 위 조문으로 그린다(위임 방향과 반대).
  트리플 술어는 간선 방향대로 읽히게 '위임받음'처럼 적는다.
제약
  강한 제약(어기면 그 간선은 틀렸다): 정의역·치역, 단계 방향,
  위임 문구
  경고(사람이 다시 볼 곳): 한 짝에 종류가 둘(종류 겹침),
  위임을 받는 위 조문이 둘 이상, 위임 문구가 있는데 받는 아래
  조문이 없음, 근거 구절이 원문에 없음
"""

import re
from collections import defaultdict
from dataclasses import dataclass

import networkx as nx

from ragkit.graph import (
    LEVELS, Concept, Edge, article_key, concept_name,
)


@dataclass(frozen=True)
class LawClass:
    """법령 문서 클래스 하나."""

    prefix: str  # 조문 id 앞부분
    name: str
    rank: int  # 0이 맨 위
    takes: str | None  # 위 법령이 이 단계에 맡길 때 쓰는 말


LAWS = {
    "법": LawClass("법", "법률", 0, None),
    "영": LawClass("영", "시행령", 1, "대통령령으로"),
    "규칙": LawClass("규칙", "시행규칙", 2, "고용노동부령으로"),
}
assert tuple(LAWS) == LEVELS  # graph.py의 단계 차례와 같아야 한다


@dataclass(frozen=True)
class Relation:
    """관계 하나: 정의역(시작 클래스) → 치역(끝 클래스)과 단계 방향."""

    name: str
    domain: str
    range: str
    upward: str  # 간선이 건너는 단계: '위로만' · '같거나 위로' · '없음'
    predicate: str  # 트리플 술어: (시작, 술어, 끝)으로 읽힌다
    meaning: str


RELATIONS = {
    "참조": Relation("참조", "조문", "조문", "같거나 위로", "참조함",
                   "다른 조문을 가리킴"),
    "위임": Relation("위임", "조문", "조문", "위로만", "위임받음",
                   "위 조문이 맡긴 세부를 아래 조문이 받음"),
    "준용": Relation("준용", "조문", "조문", "같거나 위로", "준용함",
                   "다른 조문의 규정을 가져다 씀"),
    "다룸": Relation("다룸", "조문", "개념", "없음", "다룸",
                   "조문이 정하는 핵심 개념(LLM이 뽑음)"),
}
ARTICLE_LINKS = ("참조", "위임", "준용")  # 조문끼리는 이 셋뿐


def level(article: str) -> LawClass:
    return LAWS[article.split(":")[0]]


def schema_triples() -> list[tuple[str, str, str]]:
    """온톨로지 자체를 (주어, 술어, 목적어) 트리플로."""
    out = []
    for law in LAWS.values():
        out.append((law.name, "하위 클래스", "법령 문서"))
    for law in list(LAWS.values())[1:]:
        upper = list(LAWS.values())[law.rank - 1]
        out.append((law.name, "상위 법령", upper.name))
    for rel in RELATIONS.values():
        out.append((rel.name, "정의역", rel.domain))
        out.append((rel.name, "치역", rel.range))
    return out


def article_triples(graph: nx.DiGraph, node: str
                    ) -> list[tuple[str, str, str]]:
    """조문 하나와 그 조문으로 들어오는 위임 간선을 트리플로.

    (영:33, 위임받음, 법:60)은 '영:33이 법:60에게서 위임받음'.
    """
    out = [(node, "속함", level(node).name)]
    took = RELATIONS["위임"].predicate
    for source, _, data in graph.in_edges(node, data=True):
        if "위임" in data["kinds"]:
            out.append((source, took, node))
    return out


# ---- 강한 제약: 간선 하나씩 본다

def edge_violations(edge: Edge, texts: dict[str, str]) -> list[str]:
    """규칙 간선 하나가 어긴 강한 제약(앞에서 걸리면 거기서 멈춘다)."""
    if edge.kind not in ARTICLE_LINKS:
        return ["없는 관계"]
    if edge.source not in texts or edge.target not in texts:
        return ["없는 조문"]
    if edge.source == edge.target:
        return ["자기 자신으로"]
    up = level(edge.source).rank - level(edge.target).rank
    if up < 0 or (RELATIONS[edge.kind].upward == "위로만" and up == 0):
        return ["단계 방향"]
    words = level(edge.source).takes  # 법률이면 None(받을 위가 없음)
    if edge.kind == "위임" and (words is None
                               or words not in texts[edge.target]):
        return ["위임 문구 불일치"]
    return []


def passing_edges(edges: list[Edge],
                  texts: dict[str, str]) -> list[Edge]:
    """강한 제약에 걸리지 않은 간선만(질의 전에 거를 때)."""
    return [e for e in edges if not edge_violations(e, texts)]


def law_titles(texts: dict[str, str]) -> set[str]:
    """법령 문서 이름: 세 법령 + 원문에서 「」로 부른 이름(띄어쓰기 뺌)."""
    names = {"근로기준법", "근로기준법시행령", "근로기준법시행규칙"}
    for text in texts.values():
        names |= {concept_name(t) for t in re.findall(r"「([^」]+)」",
                                                     text)}
    return names


def concept_violations(c: Concept, texts: dict[str, str],
                       titles: set[str]) -> list[str]:
    """'다룸' 간선 하나(조문 → 개념)가 어긴 강한 제약 이름들."""
    if c.article not in texts:
        return ["정의역: 없는 조문"]
    if c.name in titles:
        return ["치역: 개념 자리에 법령 이름"]
    return []


# ---- 경고

def overlapping_pairs(edges: list[Edge]) -> set[tuple[str, str]]:
    """한 조문 짝에 종류가 둘 이상 붙은 짝.

    한 조문이 같은 위 조문을 한 항에서는 위임받고 다른 항에서는
    준용할 수 있어 틀렸다고 단정하지 않는다. 1단계는 '준용한다'로
    끝나는 문장을 모두 준용으로 보므로, 준용 대상이 다른 법령·조문인
    문장이 섞였을 수 있다.
    """
    kinds = defaultdict(set)
    for e in edges:
        kinds[e.source, e.target].add(e.kind)
    return {pair for pair, k in kinds.items() if len(k) > 1}

def quote_missing(c: Concept, texts: dict[str, str]) -> bool:
    """LLM이 옮긴 근거 구절이 조문 원문에 글자 그대로 없나."""
    return c.quote not in texts.get(c.article, "")


def many_delegators(edges: list[Edge]) -> dict[str, list[str]]:
    """위임을 받는 위 조문이 둘 이상인 아래 조문 → 위 조문들."""
    uppers = defaultdict(set)
    for e in edges:
        if e.kind == "위임":
            uppers[e.source].add(e.target)
    return {k: sorted(v, key=article_key)
            for k, v in uppers.items() if len(v) > 1}


# ---- 질의: 관계 종류와 방향을 골라 따라간다

def delegated_to(graph: nx.DiGraph, node: str) -> list[str]:
    """node가 위임한 아래 조문(위임 간선을 거꾸로 따라간다)."""
    found = [a for a, _, d in graph.in_edges(node, data=True)
             if "위임" in d["kinds"]]
    return sorted(found, key=article_key)


def delegation_chains(graph: nx.DiGraph) -> list[tuple[str, ...]]:
    """법 → 영 → 규칙으로 위임이 두 번 내려간 사슬."""
    out = []
    acts = [n for n in graph if level(n).rank == 0]
    for act in sorted(acts, key=article_key):
        for decree in delegated_to(graph, act):
            if level(decree).prefix != "영":
                continue
            for rule in delegated_to(graph, decree):
                out.append((act, decree, rule))
    return out
