"""8장이 넘긴 f125를 같은 규칙 그래프로 닫는다(14장 끝, 결정 6).

uv run python -m ragkit.labs.f125_graph

f125('26주적금 중도해지 금리 몇 %?')는 근거(특약 제6조)를 찾고도
'기본약관 제11조 제2항의 이율을 준다'에서 멈춰 틀렸다(8장). 같은
정규식으로 약관의 '「수신거래 기본약관」 제11조 제2항'·'제N조'를 간선으로
만들고, 2부 최종 검색(벡터 검색, structure-500, 최신 버전만) 위에 법령에서
쓴 고침 칸(참조·위임만, 2홉, 넓힌 청크는 질문 유사도로 다시 골라 2개)을
그대로 얹는다. 풀리면 풀린 대로, 안 풀리면 안 풀린 대로 찍는다.
약관 청크는 '## 제N조' 제목으로 조문을 나눈다(한 청크에 조문이 여럿).
"""

import re

import networkx as nx

from ragkit.eval.harness import question_matrix
from ragkit.generate import answer_with_citations
from ragkit.graph import article_id, mentions, sentences, spans
from ragkit.labs import graph_rules as rules
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import (
    LATEST, answer_llm, costs, embed_llm, judge, open_fintech,
    print_cost, search_run,
)
from ragkit.labs.graph_runs import FINAL
from ragkit.labs.lawdocs import ANSWER_CACHE, JUDGE_CACHE
from ragkit.search.graph import Expand, graph_search

ITEM = "f125"
HEADING = re.compile(r"(?m)^## 제(\d+)조(?:의(\d+))?")
FIXED = rules.CELLS[4]  # 그래프 2홉 + 고침


def sections(doc_id: str, text: str) -> list[tuple[str, str]]:
    """청크 글을 '## 제N조' 제목으로 나눠 (조문 id, 글)."""
    found = list(HEADING.finditer(text))
    out = []
    for m, nxt in zip(found, found[1:] + [None]):
        end = nxt.start() if nxt else len(text)
        branch = int(m.group(2)) if m.group(2) else None
        unit = article_id(doc_id, int(m.group(1)), branch)
        out.append((unit, text[m.start():end]))
    return out


def terms_graph(chunks: list, docs: dict) -> tuple[nx.DiGraph, list]:
    """약관 조문 그래프와 청크마다 조문 목록. 「제목」은 문서 id로."""
    names = {docs[c.doc_id].title: c.doc_id for c in chunks}
    graph, chunk_units = nx.DiGraph(), []
    for chunk in chunks:
        units = []
        for unit, body in sections(chunk.doc_id, chunk.text):
            units.append(unit)
            graph.add_node(unit)
            for s in sentences(body):
                for m in spans(s, mentions(s, chunk.doc_id, names)):
                    if m.prefix is None:
                        continue
                    target = article_id(m.prefix, m.main, m.branch)
                    kind = "준용" if "준용한다" in s else "참조"
                    if target != unit:
                        graph.add_edge(unit, target, kinds={kind})
        chunk_units.append(units)
    return graph, chunk_units


def show(label: str, hits, answer, verdict) -> None:
    where = ", ".join(f"{h.chunk.doc_id}({h.chunk.meta.get('section')})"
                      for h in hits)
    print(f"[{label}] 청크 {len(hits)}개: {where}")
    print(f"  답: {answer.text()[:240]}")
    print(f"  정답성: {verdict.label or '거절'} — {verdict.reason[:160]}")


def why(run, item, graph, chunk_units, query) -> None:
    """넓히지 못했으면 까닭: 시드 청크의 조문, 근거 청크의 순위, 간선."""
    scores = run.vectors @ query
    order = sorted(range(len(scores)), key=lambda n: -scores[n])
    start = order[:rules.START_K]
    units = [u for n in start for u in chunk_units[n]]
    print(f"  시드 청크 {rules.START_K}개의 조문: "
          + (", ".join(units) if units else "없음(제N조 제목 없는 청크)"))
    ev = item.evidence[0]
    rank = next(r for r, n in enumerate(order, 1)
                if run.chunks[n].doc_id == ev.doc_id
                and run.chunks[n].start <= ev.start < run.chunks[n].end)
    source = article_id(ev.doc_id, int(ev.where[1:-1]), None)
    targets = [b for _, b in graph.out_edges(source)]
    print(f"  근거 청크 순위 {rank}위(시작 밖이면 넓히지 못함), 그래프의 "
          f"{source} → " + ", ".join(targets))


def main() -> None:
    log = costs()
    items, _ = open_fintech()
    item = next(i for i in items if i.id == ITEM)
    run = search_run(LATEST, items, log)
    with friendly_errors():
        query = question_matrix(embed_llm(log), [item])[0]
    graph, chunk_units = terms_graph(run.chunks, run.docs)
    print(f"[약관 그래프] 청크 {len(run.chunks)}개, 조문 노드 "
          f"{graph.number_of_nodes()}, 간선 {graph.number_of_edges()}")
    print(f"[{ITEM}] {item.question}")
    print(f"  근거: {item.evidence[0].doc_id} {item.evidence[0].where} → "
          f"{item.evidence[0].value}")
    titles = run.titles()
    jg = judge(log, JUDGE_CACHE, ("ch07-judge", "ch08-judge"))
    with friendly_errors():
        base = run.hits(item)
        a = answer_with_citations(answer_llm(log), FINAL, item.question,
                                  base, titles)
        show("2부 최종(벡터 검색 상위 5, 7장 답 캐시)", base, a,
             jg.correctness(item, a.text()))
        plan = Expand(FIXED.hops, FIXED.edges, rules.START_K,
                      FIXED.rerank, rules.EXPAND_CAP, rules.NAIVE_MAX)
        hits, grown = graph_search(query, run.vectors, run.chunks, graph,
                                   plan, chunk_units)
        a = answer_with_citations(answer_llm(log, ANSWER_CACHE), FINAL,
                                  item.question, hits, titles)
        show(FIXED.name, hits, a, jg.correctness(item, a.text()))
    print(f"  넓힌 조문 {len(grown)}" + (": " + ", ".join(grown[:10])
                                       if grown else ""))
    why(run, item, graph, chunk_units, query)
    print_cost(log)


if __name__ == "__main__":
    main()
