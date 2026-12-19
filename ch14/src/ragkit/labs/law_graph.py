"""조문 그래프를 만들고 잰다(14장 2단계): 규칙 그래프와 LLM 개념 그래프.

uv run python -m ragkit.labs.law_graph

① 규칙 그래프: 정규식으로 뽑은 참조·위임·준용 간선의 수와 종류, 간선으로
   만들지 않은 표현(놓친 표현), 받는 조문을 못 찾은 위임 문구
② 동결 뒤 보고(결정 3): law-v1 다중 홉 문항의 근거 조문 짝 중 규칙
   그래프에서 1홉·2홉 안에 이어진 비율
③ LLM 개념 그래프: 조문마다 개념 추출(gemini-3.5-flash-lite 구조화 출력,
   처음 한 번 223회), 비용과 간선 수
④ 관계 정확도 검토 시트: 규칙 간선·LLM 간선 무작위 각 50개, 판정 칸은
   비워 둔다(사람이 원문과 대조). 자동으로 할 수 있는 확인은 열로
"""

import csv
import random
from collections import Counter
from itertools import combinations

import networkx as nx

from ragkit.config import ANSWER_MODEL
from ragkit.graph import (
    concept_graph, hops_between, missed_counts, rule_edges, unclaimed,
)
from ragkit.labs.fintech import print_cost
from ragkit.labs.lawdocs import (
    LawSetup, concept_map, evidence_ids, kind_of, load_concepts, prepare,
)
from ragkit.labs.make_law_evalset import REVIEW_DIR
from ragkit.labs.ops import usd_of

SHEET = REVIEW_DIR / "law-graph-review.csv"
SAMPLE = 50  # 종류마다 검토할 간선 수
SAMPLE_SEED = 0
VERDICTS = ("맞음", "틀림")
COLUMNS = ["묶음", "번호", "판정", "메모", "간선 종류", "시작 조문",
           "대상", "잡은 문구", "문맥", "자동: 대상 조문 있음",
           "자동: 문구가 원문에 있음", "자동: 개념 낱말이 원문에 있음"]
HOW_TO = [
    "- 판정: 맞음 / 틀림. 원문을 열어 보고 고른다",
    "- 규칙 간선: 시작 조문이 '잡은 문구'로 정말 대상 조문을 가리키나,"
    " 간선 종류(참조·위임·준용)가 맞나. 둘 다 맞아야 맞음",
    "- LLM 간선: 대상 개념이 그 조문이 정하는 핵심 개념인가(구절이 그"
    " 개념을 보여 주나)",
    "- 자동 열은 참고다(대상 조문이 데이터에 있나, 잡은 문구·구절이"
    " 원문에 글자 그대로 있나, 개념 낱말이 원문에 있나)",
]
MULTI = "다중 홉"


# ---- ① 규칙 그래프

def rule_report(setup: LawSetup) -> None:
    g, edges = setup.graph, setup.edges
    kinds = Counter(e.kind for e in edges)
    _, skipped = rule_edges(setup.docs)
    print(f"[규칙 그래프] 노드(조문) {g.number_of_nodes()}, 간선 "
          f"{len(edges)}(" + ", ".join(f"{k} {kinds[k]}"
                                       for k in ("참조", "위임", "준용"))
          + f"), 조문 짝 {g.number_of_edges()}")
    pairs = Counter((e.source.split(":")[0], e.target.split(":")[0])
                    for e in edges)
    print("  법령 단계별(인용하는 → 인용된): " + ", ".join(
        f"{a}→{b} {n}" for (a, b), n in sorted(pairs.items())))
    lonely = [n for n in g if g.degree(n) == 0]
    parts = nx.number_weakly_connected_components(g)
    print(f"  간선이 하나도 없는 조문 {len(lonely)}, 이어진 덩어리 "
          f"{parts}개(외톨이 포함)")
    dangling = [e for e in edges if not e.exists]
    print(f"  대상 조문이 데이터에 없는 인용 {len(dangling)}")
    missed = missed_counts(setup.docs) + skipped
    print("[놓친 표현] 간선으로 만들지 않은 것: " + ", ".join(
        f"{k} {v}" for k, v in missed.items() if v))
    gone = unclaimed(setup.docs, g)
    print(f"  위임 문구가 있는데 받는 아래 조문을 못 찾음 {len(gone)}: "
          + ", ".join(gone))
    example(setup, "법:60")


def example(setup: LawSetup, node: str) -> None:
    g = setup.graph
    lines = [f"{b} {sorted(d['kinds'])[0]}"
             for _, b, d in g.out_edges(node, data=True)]
    lines += [f"{a}(받음) {sorted(d['kinds'])[0]}"
              for a, _, d in g.in_edges(node, data=True)]
    print(f"[보기] {node}의 이웃 {len(lines)}: " + ", ".join(lines))


# ---- ② 결정 3: 근거 짝 중 그래프로 이어진 비율

def link_report(setup: LawSetup, graph: nx.DiGraph, name: str) -> None:
    items = [i for i in setup.items if kind_of(i) == MULTI]
    near = Counter()
    pairs = 0
    joined = Counter()
    for item in items:
        ids = evidence_ids(item)
        for a, b in combinations(ids, 2):
            pairs += 1
            n = hops_between(graph, a, b)
            if n is not None:
                near[n] += 1
        for limit in (1, 2):
            joined[limit] += connected(graph, ids, limit)
    one, two = near[1], near[1] + near[2]
    print(f"[{name}] 다중 홉 {len(items)}문항의 근거 조문 짝 {pairs}개: "
          f"1홉 {one}({one / pairs:.0%}), 2홉 안 {two}({two / pairs:.0%}),"
          f" 이어지지 않음 {pairs - two}({(pairs - two) / pairs:.0%})")
    print(f"  근거 조문이 모두 한 덩어리로 이어진 문항: 1홉 간선만 "
          f"{joined[1]}/{len(items)}, 2홉까지 {joined[2]}/{len(items)}")


def connected(graph: nx.DiGraph, ids: list[str], limit: int) -> bool:
    """근거 조문끼리 limit홉 안이면 잇고, 모두 한 덩어리인가."""
    small = nx.Graph()
    small.add_nodes_from(ids)
    for a, b in combinations(ids, 2):
        if hops_between(graph, a, b, limit) is not None:
            small.add_edge(a, b)
    return nx.is_connected(small)


# ---- ③ LLM 개념 그래프

def concept_report(setup: LawSetup, mark: int) -> None:
    concepts, g = setup.concepts, setup.concept_graph
    names = Counter(c.name for c in concepts)
    entries = [e for e in setup.log.entries[mark:]
               if e.model == ANSWER_MODEL]
    tokens = sum(e.input_tokens + e.output_tokens for e in entries)
    print(f"[LLM 개념 그래프] {ANSWER_MODEL} {len(entries)}회(조문마다 "
          f"한 번), 토큰 {tokens:,}, 처음 만들 때 비용 "
          f"${usd_of(entries):.6f}(색인 때 한 번, 질문당 비용에 넣지 않음)")
    shared = sum(1 for n in names.values() if n > 1)
    print(f"  조문-개념 간선 {len(concepts)}, 개념 {len(names)}개(두 조문 "
          f"이상이 가진 것 {shared}), 같은 개념으로 이어진 조문 짝 "
          f"{g.number_of_edges() // 2}")
    degree = [g.out_degree(n) for n in g]
    lonely = sum(d == 0 for d in degree)
    print(f"  조문당 이웃 평균 {sum(degree) / len(degree):.1f}, 이웃 없는 "
          f"조문 {lonely}. 가장 많이 나온 개념: " + ", ".join(
              f"{k} {v}" for k, v in names.most_common(5)))


# ---- ④ 관계 정확도 검토 시트

def rule_rows(setup: LawSetup) -> list[dict]:
    texts = {d.id: d.text for d in setup.docs}
    rng = random.Random(SAMPLE_SEED)
    rows = []
    for n, e in enumerate(rng.sample(setup.edges, SAMPLE), 1):
        rows.append({
            "묶음": "규칙", "번호": f"r{n:02d}", "간선 종류": e.kind,
            "시작 조문": e.source, "대상": e.target, "잡은 문구": e.quote,
            "문맥": e.sentence[:200],
            "자동: 대상 조문 있음": yes(e.target in texts),
            "자동: 문구가 원문에 있음": yes(e.quote in texts[e.source]),
        })
    return rows


def concept_rows(setup: LawSetup) -> list[dict]:
    texts = {d.id: d.text for d in setup.docs}
    rng = random.Random(SAMPLE_SEED)
    rows = []
    for n, c in enumerate(rng.sample(setup.concepts, SAMPLE), 1):
        text = texts[c.article]
        rows.append({
            "묶음": "LLM", "번호": f"c{n:02d}", "간선 종류": "개념",
            "시작 조문": c.article, "대상": c.name, "잡은 문구": c.quote,
            "문맥": text[:200],
            "자동: 대상 조문 있음": "-",
            "자동: 문구가 원문에 있음": yes(c.quote in text),
            "자동: 개념 낱말이 원문에 있음": yes(
                c.name in text.replace(" ", "")),
        })
    return rows


def yes(flag: bool) -> str:
    return "예" if flag else "아니오"


def judged(path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if r["판정"].strip()]


def same_rows(path, rows: list[dict]) -> bool:
    """판정·메모 열을 뺀 나머지가 기존 시트와 같은가."""
    keep = [c for c in COLUMNS if c not in ("판정", "메모")]
    with path.open(encoding="utf-8-sig", newline="") as f:
        old = [[r.get(c) or "" for c in keep] for r in csv.DictReader(f)]
    return old == [[r.get(c) or "" for c in keep] for r in rows]


def write_sheet(rows: list[dict]) -> str:
    """판정이 든 시트는 덮지 않는다. 내용이 같으면 그대로 두고,
    다를 때만 -new로 쓴다."""
    path = SHEET
    if judged(SHEET):
        if same_rows(SHEET, rows):
            return str(SHEET)
        path = SHEET.with_name(SHEET.stem + "-new.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 그래프 관계 정확도 검토 시트(규칙 50 + LLM 50)", "",
             *HOW_TO, ""]
    for r in rows:
        auto = [f"{k[4:]} {r[k]}" for k in COLUMNS[9:] if r.get(k)]
        lines += [f"## {r['번호']} [{r['묶음']}·{r['간선 종류']}] "
                  f"{r['시작 조문']} → {r['대상']}", "",
                  f"- 잡은 문구: {r['잡은 문구']}",
                  f"- 문맥: {r['문맥']}", f"- 자동: {', '.join(auto)}",
                  "- 판정: ", ""]
    path.with_suffix(".md").write_text("\n".join(lines), "utf-8")
    return str(path)


def precision(rows: list[dict]) -> None:
    """자동 확인 수, 그리고 판정이 채워졌으면 묶음별 정밀도."""
    auto = Counter((r["묶음"], r["자동: 문구가 원문에 있음"])
                   for r in rows)
    print(f"  자동 확인: 문구가 원문에 있음 규칙 {auto['규칙', '예']}/"
          f"{SAMPLE}, LLM {auto['LLM', '예']}/{SAMPLE}")
    done = judged(SHEET)
    if not done:
        print("  판정 전(사람 검토 칸 빈칸)")
        return
    for group in ("규칙", "LLM"):
        mine = [r for r in done if r["묶음"] == group]
        ok = sum(r["판정"].strip() == VERDICTS[0] for r in mine)
        print(f"  {group} 간선 정밀도 {ok}/{len(mine)}"
              f"({ok / max(1, len(mine)):.0%}, 검토자 판정)")


def main() -> None:
    setup = prepare(concepts=False)
    rule_report(setup)
    link_report(setup, setup.graph, "결정 3 · 규칙 그래프")
    mark = len(setup.log.entries)
    setup.concepts = load_concepts(setup.docs, setup.log)
    setup.concept_graph = concept_graph(concept_map(setup))
    concept_report(setup, mark)
    link_report(setup, setup.concept_graph, "참고 · LLM 개념 그래프")
    rows = rule_rows(setup) + concept_rows(setup)
    path = write_sheet(rows)
    print(f"[검토 시트] {path}(.md): 규칙 {SAMPLE} + LLM {SAMPLE}, "
          f"시드 {SAMPLE_SEED}")
    precision(rows)
    print_cost(setup.log)


if __name__ == "__main__":
    main()
