"""법령 그래프를 온톨로지에 대 본다(14장 온톨로지 절).

uv run python -m ragkit.labs.ontology_check

① 온톨로지: 클래스·관계(정의역 → 치역, 단계 방향)와 트리플 보기
② 규칙 간선 327·LLM '다룸' 간선 761을 제약에 대 보고 위반을 센다
③ 관계 정확도 시트(규칙 50 + LLM 50)의 검토자 판정과 견준다:
   제약에 걸린 간선은 정말 틀린 간선이었나
④ 질의: 관계 종류와 방향을 골라 따라가기(위임 간선을 거꾸로 따라
   아래로), 강한 제약에 걸린 간선을 빼고 다시 묻기
키 없이 돈다(개념은 cache/ch14-concepts에서 재생, 새 API 호출 0).
"""

import csv

from ragkit.graph import Concept, build_graph, rule_edges, unclaimed
from ragkit.labs.fintech import costs, print_cost
from ragkit.labs.law_graph import SHEET, VERDICTS
from ragkit.labs.lawdocs import load_concepts
from ragkit.law import read_laws
from ragkit.law_ontology import (
    LAWS, RELATIONS, article_triples, concept_violations,
    delegated_to, delegation_chains, edge_violations, law_titles,
    many_delegators, overlapping_pairs, passing_edges, quote_missing,
    schema_triples,
)
from ragkit.search.graph import neighbors

EXAMPLE = "법:60"
DROP_EXAMPLE = "법:64"  # 강한 제약에 걸린 위임 간선이 들어오는 조문
STRONG = ["없는 조문", "자기 자신으로", "단계 방향", "위임 문구 불일치"]
OVERLAP = "종류 겹침"
WARN = "위 조문 둘 이상"
LAW_NAMED = "치역: 개념 자리에 법령 이름"
NO_QUOTE = "근거 구절이 원문에 없음"


# ---- ① 온톨로지

def show_ontology(graph) -> None:
    chain = " > ".join(law.name for law in LAWS.values())
    print(f"[온톨로지] 클래스: 법령 문서({chain}), 조문, 개념")
    print("  간선은 인용하는 조문 → 인용된 조문. 위임은 위 법령이 아래 "
          "법령에 맡기므로 위임 간선은 아래 → 위(위임 방향과 반대)")
    for rel in RELATIONS.values():
        print(f"  {rel.name}  {rel.domain} → {rel.range}, 간선 단계 "
              f"{rel.upward}, 술어 '{rel.predicate}': {rel.meaning}")
    schema = schema_triples()
    picked = [t for t in schema if t[0] in ("시행령", "위임")]
    data = article_triples(graph, EXAMPLE)
    print(f"[트리플 보기] 스키마 {len(schema)}개 중 {len(picked)}개, "
          f"{EXAMPLE} 데이터 {len(data)}개")
    for s, p, o in picked + data:
        print(f"  ({s}, {p}, {o})")


# ---- ② 위반 세기

def rule_flags(edges, texts) -> dict[tuple, list[str]]:
    """규칙 간선마다 어긴 강한 제약."""
    return {(e.source, e.target, e.kind): edge_violations(e, texts)
            for e in edges}


def count_by_name(flags: dict, names: list[str]) -> str:
    return ", ".join(
        f"{n} {sum(n in f for f in flags.values())}" for n in names)


def rule_report(docs, edges, graph, flags) -> None:
    bad = [k for k, f in flags.items() if f]
    print(f"[규칙 간선 {len(edges)}] 강한 제약 위반 {len(bad)}: "
          + count_by_name(flags, STRONG))
    print("  자기 자신으로·단계 방향 0은 1단계 규칙(graph.py)이 "
          "처음부터 막아서다")
    hit = [k for k in bad if "위임 문구 불일치" in flags[k]]
    print("  위임 문구 불일치: " + ", ".join(
        f"{s}→{t}" for s, t, _ in hit))
    print("  1단계가 위임 문구를 조 단위로, 단계를 가리지 않고 찾아 "
          "생겼다(예: 규칙:3은 법:24 ③을 불렀으나 문구는 ④항의 "
          "'대통령령으로')")
    pairs = sorted(overlapping_pairs(edges))
    print(f"  경고 · {OVERLAP}(한 짝에 종류 둘, 준용 대상이 다른 "
          f"법령·조문일 수 있음) 짝 {len(pairs)}: " + ", ".join(
              f"{s}→{t}({'·'.join(sorted(graph[s][t]['kinds']))})"
              for s, t in pairs))
    many = many_delegators(edges)
    links = sum(len(v) for v in many.values())
    top = sorted(many.items(), key=lambda kv: -len(kv[1]))[:5]
    print(f"  경고 · 위임을 받는 {WARN}인 아래 조문 {len(many)}"
          f"(위임 간선 {links}): "
          + ", ".join(f"{k} {len(v)}" for k, v in top) + " …")
    gone = unclaimed(docs, graph)
    print(f"  경고 · 위임 문구가 있는데 받는 아래 조문 없음 "
          f"{len(gone)}: " + ", ".join(gone))


def concept_report(concepts, texts, titles) -> None:
    bad = [c for c in concepts if concept_violations(c, texts, titles)]
    print(f"[LLM 간선(다룸) {len(concepts)}] 강한 제약 위반 {len(bad)}"
          f"({LAW_NAMED}): " + ", ".join(
              f"{c.article} {c.name}" for c in bad))
    loose = sum(quote_missing(c, texts) for c in concepts)
    print(f"  경고 · {NO_QUOTE} {loose}")


# ---- ③ 검토자 판정과 견주기

def sheet_rows() -> list[dict]:
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["판정"].strip()]


def wrong(row: dict) -> bool:
    return row["판정"].strip() != VERDICTS[0]


def table_row(group: str, rule: str, rows: list[dict],
              caught) -> str:
    hit = [r for r in rows if caught(r)]
    miss = [r for r in rows if not caught(r)]
    return (f"| {group} | {rule} | {len(hit)} | "
            f"{sum(map(wrong, hit))} | {len(miss)} | "
            f"{sum(map(wrong, miss))} |")


def verdict_table(flags, edges, texts, titles) -> None:
    rows = sheet_rows()
    rule = [r for r in rows if r["묶음"] == "규칙"]
    llm = [r for r in rows if r["묶음"] == "LLM"]
    many = many_delegators(edges)

    def strong(r):
        return bool(flags[r["시작 조문"], r["대상"], r["간선 종류"]])

    def warned(r):
        return r["간선 종류"] == "위임" and r["시작 조문"] in many

    def concept(r):
        return Concept(r["시작 조문"], r["대상"], r["잡은 문구"])

    print(f"[검토자 판정과 견주기] 시트 {SHEET.name}: 규칙 {len(rule)}"
          f"·LLM {len(llm)}(무작위, 시드 0, AI 검토·저자 미확인)")
    print("| 묶음 | 제약 | 걸린 간선 | 그중 틀림 | 안 걸린 간선 "
          "| 그중 틀림 |")
    print("|---|---|---|---|---|---|")
    print(table_row("규칙", "강한 제약", rule, strong))
    print(table_row("규칙", f"경고({WARN})", rule, warned))
    print(table_row("LLM", "강한 제약", llm, lambda r: bool(
        concept_violations(concept(r), texts, titles))))
    print(table_row("LLM", "경고(근거 구절)", llm,
                    lambda r: quote_missing(concept(r), texts)))
    print("  표본이 50개씩이라 비율은 참고만 한다. 제약은 이 시트의 "
          "판정을 본 뒤에 적었다(결과 전 고정이 아님)")
    print(f"  경고({WARN})의 걸림·틀림도 판정을 본 뒤 정한 경고라, "
          "새 표본에서 다시 재기 전에는 성능으로 보지 않는다")


# ---- ④ 질의

def query_report(graph) -> None:
    kinds = tuple(RELATIONS)[:3]
    around = neighbors(graph, EXAMPLE, kinds)
    down = delegated_to(graph, EXAMPLE)
    print(f"[질의] {EXAMPLE}에서: 종류·방향 없이 이웃 {len(around)}"
          f"(14장 넓히기), 위임 간선을 거꾸로 따라 위임받은 아래 조문 "
          f"{len(down)}: " + ", ".join(down))
    chains = delegation_chains(graph)
    print(f"[질의] 법 → 영 → 규칙으로 위임이 두 번 내려간 사슬 "
          f"{len(chains)}: " + ", ".join(" → ".join(c) for c in chains))


def checked_report(graph, checked, dropped: int) -> None:
    """강한 제약에 걸린 간선을 뺀 그래프에서 같은 질의."""
    before = delegated_to(graph, DROP_EXAMPLE)
    after = delegated_to(checked, DROP_EXAMPLE)
    gone = [a for a in before if a not in after]
    chains = (len(delegation_chains(graph)),
              len(delegation_chains(checked)))
    print(f"[질의] 강한 제약에 걸린 간선 {dropped}개를 빼고 다시: "
          f"{DROP_EXAMPLE}에서 위임받은 아래 조문 {len(before)} → "
          f"{len(after)}(빠짐: {', '.join(gone)}), "
          f"사슬 {chains[0]} → {chains[1]}")


def main() -> None:
    log = costs()
    _, docs = read_laws()
    texts = {d.id: d.text for d in docs}
    edges, _ = rule_edges(docs)
    graph = build_graph(docs, edges)
    concepts = load_concepts(docs, log)
    titles = law_titles(texts)
    show_ontology(graph)
    flags = rule_flags(edges, texts)
    rule_report(docs, edges, graph, flags)
    concept_report(concepts, texts, titles)
    verdict_table(flags, edges, texts, titles)
    query_report(graph)
    kept = passing_edges(edges, texts)
    checked_report(graph, build_graph(docs, kept), len(edges) - len(kept))
    print_cost(log)


if __name__ == "__main__":
    main()
