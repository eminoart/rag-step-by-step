"""그래프 확장 검색(14장): 벡터 검색으로 시드 청크 → 간선 따라 넓히기.

  1) 벡터 검색 상위 start_k개 청크가 시드다(그 청크의 조문 = 시작 조문)
  2) 시작 조문의 이웃 조문을 '그래프 차례'로 모은다. 간선 방향은 보지
     않는다. 시작 조문 순위대로, 한 조문의 이웃은 간선 종류 차례 →
     조문 차례(법 → 영 → 규칙, 조 번호 순). 1홉을 다 넣고 2홉
  3) 넓힌 조문의 청크를 붙인다
     고치기 전: 그래프 차례대로 청크를 모두, naive_max개에서 멈춤
     코사인 재선별(rerank): 질문과 코사인 유사도가 높은 cap개만
조문 하나가 노드 하나이고 청크 몇 개를 가진다(units_of). 법령은 청크의
문서 id가 곧 조문이다. 한 청크에 조문이 여럿이면(8장 약관 청크)
chunk_units로 청크마다 조문 목록을 준다.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from ragkit.graph import article_key
from ragkit.pipeline import Hit


@dataclass(frozen=True)
class Expand:
    hops: int
    kinds: tuple[str, ...]  # 따라갈 간선 종류(이 차례가 이웃 차례)
    start_k: int
    rerank: bool = False
    cap: int = 2  # rerank일 때 넣는 청크 수
    naive_max: int = 15  # rerank가 아닐 때 안전 상한


def neighbors(graph: nx.DiGraph, node: str,
              kinds: tuple[str, ...]) -> list[str]:
    """방향 없이 본 이웃 중 kinds 간선으로 이어진 것, 그래프 차례로."""
    if node not in graph:
        return []
    found: dict[str, int] = {}
    links = [(b, d) for _, b, d in graph.out_edges(node, data=True)]
    links += [(a, d) for a, _, d in graph.in_edges(node, data=True)]
    for other, data in links:
        ranks = [kinds.index(k) for k in data["kinds"] if k in kinds]
        if ranks:
            found[other] = min(found.get(other, len(kinds)), *ranks)
    return sorted(found, key=lambda n: (found[n], article_key(n)))


def expand(graph: nx.DiGraph, starts: list[str], hops: int,
           kinds: tuple[str, ...]) -> list[str]:
    """시작 조문에서 hops까지 넓힌 조문(시작 조문은 빼고, 차례대로)."""
    seen = set(starts)
    layer, out = list(starts), []
    for _ in range(hops):
        nxt = []
        for node in layer:
            for other in neighbors(graph, node, kinds):
                if other not in seen:
                    seen.add(other)
                    nxt.append(other)
        out += nxt
        layer = nxt
    return out


def units_of(chunk_units: list[list[str]]) -> dict[str, list[int]]:
    """조문 id → 그 조문을 가진 청크 번호들(청크 차례)."""
    out: dict[str, list[int]] = {}
    for n, units in enumerate(chunk_units):
        for unit in units:
            out.setdefault(unit, []).append(n)
    return out


def graph_search(query: np.ndarray, vectors: np.ndarray, chunks: list,
                 graph: nx.DiGraph, plan: Expand,
                 chunk_units: list[list[str]] | None = None
                 ) -> tuple[list[Hit], list[str]]:
    """(답에 넣을 청크들, 넓힌 조문들). vectors·query는 길이 1."""
    chunk_units = chunk_units or [[c.doc_id] for c in chunks]
    units = units_of(chunk_units)
    scores = vectors @ query
    start = [int(n) for n in np.argsort(-scores, kind="stable")
             [:plan.start_k]]
    starts = list(dict.fromkeys(u for n in start for u in chunk_units[n]))
    grown = expand(graph, starts, plan.hops, plan.kinds)
    taken = set(start)
    extra = list(dict.fromkeys(n for a in grown for n in units.get(a, [])
                               if n not in taken))
    if plan.rerank:
        extra = sorted(extra, key=lambda n: -scores[n])[:plan.cap]
    else:
        extra = extra[:plan.naive_max]
    hits = [Hit(chunks[n], float(scores[n])) for n in start + extra]
    return hits, grown
