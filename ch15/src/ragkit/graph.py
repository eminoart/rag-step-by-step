"""조문 그래프(14장): 규칙(정규식)으로 참조·위임·준용 간선을 뽑는다.

마디 = 조문(문서 id 그대로 '법:60', '영:30', '규칙:9'). 간선은 '인용하는
조문 → 인용된 조문' 방향으로 networkx DiGraph에 넣는다. 넓힐 때는
양방향 이웃을 본다(search/graph.py).

인용 표기는 법제처 『법령 입안·심사 기준』(research C2)을 따른다.
  제60조 · 제60조제1항 · 제43조의2     같은 법령 안(접두 없음)
  법 제60조 · 영 제30조                 하위 법령이 상위 법령을 부름
  이 영 제5조 · 「근로기준법」 제2조    이 법령 / 이름을 적은 법령
  같은 조                               같은 문장 앞에서 부른 조
  제2조·제3조 및 제5조                  묶음은 앞의 접두를 이어받음
  제2조부터 제5조까지                   사이 조문도 모두
'같은 법'·「다른 법령」은 이 데이터 밖이라 간선으로 만들지 않고 센다.

LLM 개념 그래프(비교 한 칸): 조문마다 LLM이 핵심 개념 몇 개와 그 개념이
드러난 구절을 구조화 출력으로 돌려준다. 같은 개념을 가진 조문끼리 잇는다.

간선 종류(labs/graph_rules.py 설명과 같음)
  준용  그 인용이 든 문장이 '준용한다'로 끝남
  위임  하위 법령 조문이 상위 법령 조문을 불렀고, 불린 조문에
        '대통령령으로'·'고용노동부령으로'가 있음
  참조  나머지
"""

import json
import re
from collections import Counter
from dataclasses import dataclass

import networkx as nx

from ragkit.parse import Doc

LEVELS = ("법", "영", "규칙")  # 위 → 아래
NAMES = {"근로기준법": "법", "근로기준법 시행령": "영",
         "근로기준법 시행규칙": "규칙"}
# 위 법령이 아래로 넘기는 말. 영은 법의 '대통령령으로…'를 따옴표로
# 옮겨 적으니 영에서는 고용노동부령으로 넘기는 말만 본다
DELEGATES = {"법": ("대통령령으로", "고용노동부령으로"),
             "영": ("고용노동부령으로",)}
WHO = (r"「[^」]+」(?:\(이하 [^)]*\))?\s?|같은 (?:법|영|규칙)\s?|이 (?:법|영|규칙)\s?"
       r"|(?<![가-힣])(?:법|영|규칙)\s")
REF = re.compile(
    rf"(?P<who>{WHO})?"
    r"제\s?(?P<main>\d+)조(?:의\s?(?P<branch>\d+))?"
    r"(?P<tail>(?:\s?제\s?\d+[항호](?:의\s?\d+)?)*)"
    r"|(?P<same>같은 조(?:\s?제\s?\d+[항호](?:의\s?\d+)?)*)")
# 앞 인용과 이 인용 사이에 항·호와 이음말만 있으면 앞의 접두를 잇는다
DETAIL = re.compile(r"제\s?\d+[항호](?:의\s?\d+)?|본문|단서|전단|후단"
                    r"|각 호 외의 부분")
JOIN = re.compile(r"(?:\s|·|ㆍ|,|및|또는|와|과|부터|이나|나)+")
SENTENCE = re.compile(r"(?<=다\.)\s+|\n")
# 놓친 표현을 세는 데만 쓴다(간선은 만들지 않음)
MISSED = {
    "같은 항·같은 호(같은 조문 안)": re.compile(r"같은 (?:항|호)"),
    "이 조(같은 조문 안)": re.compile(r"이 조(?![가-힣])"),
    "별표(데이터에 본문 없음)": re.compile(r"별표\s?\d+"),
}


@dataclass(frozen=True)
class Edge:
    """인용 하나. exists가 False면 불린 조문이 데이터에 없다."""

    source: str
    target: str
    kind: str  # 참조 · 위임 · 준용
    quote: str  # 원문에서 잡은 글자 그대로
    sentence: str
    exists: bool = True


@dataclass(frozen=True)
class Mention:
    """정규식이 잡은 인용 하나(풀기 전)."""

    prefix: str | None  # 법 · 영 · 규칙, 데이터 밖이면 None
    main: int
    branch: int | None
    start: int
    end: int
    quote: str
    same: bool = False  # '같은 조'


def article_id(prefix: str, main: int, branch: int | None) -> str:
    return f"{prefix}:{main}" + (f"의{branch}" if branch else "")


def article_key(node: str) -> tuple:
    """조문 차례: 법 → 영 → 규칙, 조 번호, 가지 번호."""
    prefix, _, number = node.partition(":")
    main, _, branch = number.partition("의")
    rank = LEVELS.index(prefix) if prefix in LEVELS else len(LEVELS)
    return (rank, prefix, int(main or 0), int(branch or 0))


def resolve_who(who: str | None, own: str, last_name: str | None,
                inherited: str | None, names: dict[str, str]
                ) -> tuple[str | None, str | None]:
    """접두 글자 → (법령 접두, 이 문장에서 마지막으로 부른 법령 이름)."""
    if who is None:
        return inherited or own, last_name
    who = who.strip()
    if who.startswith("「"):
        name = who[1:who.index("」")]
        return names.get(name), name
    if who.startswith("같은 "):  # 앞에서 부른 법령으로 되돌린다
        return names.get(last_name or ""), last_name
    return who.removeprefix("이 "), last_name


def joins(gap: str) -> bool:
    return JOIN.fullmatch(DETAIL.sub("", gap)) is not None


def mentions(text: str, own: str,
             names: dict[str, str] = NAMES) -> list[Mention]:
    """한 문장에서 인용을 차례로 잡는다. own은 이 조문의 접두,
    names는 「」 안 이름 → 접두(14장 끝 f125는 약관 제목 → 문서 id)."""
    found, last_name, prev = [], None, None
    for m in REF.finditer(text):
        if m.group("same"):
            if prev is not None:  # 앞에서 부른 조로, 묶음도 이어 간다
                prev = Mention(prev.prefix, prev.main, prev.branch,
                               m.start(), m.end(), m.group(0), True)
                found.append(prev)
            continue
        joined = prev is not None and m.group("who") is None and \
            joins(text[prev.end:m.start()])
        inherited = prev.prefix if joined else None
        prefix, last_name = resolve_who(m.group("who"), own, last_name,
                                        inherited, names)
        if joined and prev.prefix is None:
            prefix = None  # 다른 법령 묶음은 끝까지 다른 법령
        branch = int(m.group("branch")) if m.group("branch") else None
        prev = Mention(prefix, int(m.group("main")), branch, m.start(),
                       m.end(), m.group(0).strip())
        found.append(prev)
    return found


def spans(text: str, found: list[Mention]) -> list[Mention]:
    """'제2조부터 제5조까지'의 사이 조문을 더한다(가지 조문 빼고)."""
    out = []
    for a, b in zip([None] + found, found):
        out.append(b)
        if a is None or a.prefix is None or a.prefix != b.prefix:
            continue
        between = text[a.end:b.start]
        if "부터" in between and text[b.end:b.end + 4].strip()[:2] \
                == "까지":
            for main in range(a.main + 1, b.main):
                out.append(Mention(a.prefix, main, None, a.start, b.end,
                                   text[a.start:b.end + 2]))
    return out


def delegates(article: str, text: str) -> bool:
    """이 조문이 아래 법령에 정하라고 넘기는 말을 가졌나."""
    words = DELEGATES.get(article.split(":")[0], ())
    return any(w in text for w in words)


def edge_kind(source: str, target: str, sentence: str,
              texts: dict[str, str]) -> str:
    if re.search(r"준용한다\.?\s*$", sentence.strip()):
        return "준용"
    lower = article_key(source)[0] > article_key(target)[0]
    if lower and delegates(target, texts.get(target, "")):
        return "위임"
    return "참조"


def sentences(text: str) -> list[str]:
    return [s for s in SENTENCE.split(text) if s.strip()]


def doc_edges(doc: Doc, texts: dict[str, str]) -> tuple[list[Edge], Counter]:
    """한 조문의 간선과 간선이 되지 않은 인용 수."""
    own = doc.meta["prefix"]
    edges, skipped = [], Counter()
    for sentence in sentences(doc.text):
        found = spans(sentence, mentions(sentence, own))
        for m in found:
            if m.prefix is None:
                skipped["다른 법령(데이터 밖)"] += 1
                continue
            target = article_id(m.prefix, m.main, m.branch)
            if target == doc.id:
                skipped["자기 조문"] += 1
                continue
            kind = edge_kind(doc.id, target, sentence, texts)
            edges.append(Edge(doc.id, target, kind, m.quote, sentence,
                              target in texts))
    return edges, skipped


def rule_edges(docs: list[Doc]) -> tuple[list[Edge], Counter]:
    """모든 조문의 인용. 같은 (시작, 대상, 종류)는 처음 것 하나만."""
    texts = {d.id: d.text for d in docs}
    seen, out, skipped = set(), [], Counter()
    for doc in docs:
        edges, missed = doc_edges(doc, texts)
        skipped += missed
        for e in edges:
            key = (e.source, e.target, e.kind)
            if key not in seen:
                seen.add(key)
                out.append(e)
    return out, skipped


def build_graph(docs: list[Doc], edges: list[Edge]) -> nx.DiGraph:
    """조문 마디 + 있는 조문 사이 간선. 간선의 kinds = 종류 집합."""
    graph = nx.DiGraph()
    graph.add_nodes_from(d.id for d in docs)
    for e in edges:
        if not e.exists:
            continue
        if graph.has_edge(e.source, e.target):
            graph[e.source][e.target]["kinds"].add(e.kind)
        else:
            graph.add_edge(e.source, e.target, kinds={e.kind})
    return graph


def missed_counts(docs: list[Doc]) -> Counter:
    """간선으로 만들지 않은 표현(README '놓친 표현')."""
    counts = Counter()
    for doc in docs:
        for name, pattern in MISSED.items():
            counts[name] += len(pattern.findall(doc.text))
    return counts


def unclaimed(docs: list[Doc], graph: nx.DiGraph) -> list[str]:
    """위임 문구가 있는데 아래 법령에서 받는 간선이 없는 조문."""
    out = []
    for doc in docs:
        if not delegates(doc.id, doc.text):
            continue
        incoming = [k for _, _, k in graph.in_edges(doc.id, "kinds")]
        if not any("위임" in kinds for kinds in incoming):
            out.append(doc.id)
    return out


def hops_between(graph: nx.DiGraph, a: str, b: str,
                 limit: int = 2) -> int | None:
    """방향 없이 본 a와 b 사이 간선 수(limit보다 멀면 None)."""
    if a not in graph or b not in graph:
        return None
    undirected = graph.to_undirected(as_view=True)
    try:
        n = nx.shortest_path_length(undirected, a, b)
    except nx.NetworkXNoPath:
        return None
    return n if n <= limit else None


def concept_graph(concepts: dict[str, list[str]]) -> nx.DiGraph:
    """LLM 개념 그래프: 같은 개념을 가진 조문끼리 '개념' 간선(양쪽)."""
    holders: dict[str, list[str]] = {}
    for article, names in concepts.items():
        for name in dict.fromkeys(names):
            holders.setdefault(name, []).append(article)
    graph = nx.DiGraph()
    graph.add_nodes_from(concepts)
    for name, articles in holders.items():
        for a in articles:
            for b in articles:
                if a == b:
                    continue
                if graph.has_edge(a, b):
                    graph[a][b]["concepts"].add(name)
                else:
                    graph.add_edge(a, b, kinds={"개념"},
                                   concepts={name})
    return graph


# ---- LLM 개념 추출(비교 한 칸)

MAX_CONCEPTS = 5
CONCEPT_SCHEMA = {
    "type": "object",
    "properties": {"concepts": {
        "type": "array", "maxItems": MAX_CONCEPTS,
        "items": {"type": "object", "properties": {
            "name": {"type": "string"},
            "quote": {"type": "string"},
        }, "required": ["name", "quote"]},
    }},
    "required": ["concepts"],
}
CONCEPT_PROMPT = """다음은 근로기준법령의 조문 하나입니다.
이 조문이 정하는 핵심 법률 개념을 1~{n}개 뽑으세요.
- 개념은 '연차 유급휴가', '통상임금', '해고 예고'처럼 짧은 명사구로
- '근로자', '사용자', '고용노동부장관'처럼 거의 모든 조문에 나오는
  말은 빼세요
- quote에는 그 개념이 드러난 조문 속 구절을 고치지 말고 그대로
  (40자 이내) 옮기세요

[조문] {title}
{text}"""


@dataclass(frozen=True)
class Concept:
    article: str
    name: str
    quote: str


def concept_config() -> dict:
    return {"response_mime_type": "application/json",
            "response_json_schema": CONCEPT_SCHEMA}


def concept_name(name: str) -> str:
    """'연차 유급 휴가'와 '연차유급휴가'를 같은 개념으로(띄어쓰기만)."""
    return re.sub(r"\s+", "", name)


def extract_concepts(llm, doc: Doc) -> list[Concept]:
    """조문 하나의 개념(llm은 concept_config로 만든 캐시 LLM)."""
    prompt = CONCEPT_PROMPT.format(n=MAX_CONCEPTS, title=doc.title,
                                   text=doc.text)
    data = json.loads(llm.generate(prompt).text)
    out = []
    for c in data["concepts"][:MAX_CONCEPTS]:
        name = concept_name(c["name"])
        if name:
            out.append(Concept(doc.id, name, c["quote"].strip()))
    return out
