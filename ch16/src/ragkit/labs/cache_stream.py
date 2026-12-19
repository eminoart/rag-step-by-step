"""캐시 두 층(13장): 비슷한 질문이 또 오면 적중률과 잘못 적중을 잰다.

uv run python -m ragkit.labs.cache_stream

지연 측정 질의 490개(평가 세트 초안 98 + 바꿔 쓴 변형 392)에, 버전이 든
질의의 버전 번호만 바꾼 짝(규칙으로 만듦, 합성 0회)을 더해 정해진 순서
(STREAM_SEED)로 흘린다. 질의마다 '캐시가 없었다면 받았을 답'은 기준
파이프라인으로 만들어 둔다(응답 캐시 ch13-answers-stream, 평가 세트 원
질문은 12장 답 그대로). 칸마다 적중하면 캐시에 있던 답을 돌려준다.

지연은 계산이다: 캐시 조회 시간은 이 PC에서 재고, 질의 임베딩·검색·
생성 시간은 기준선 기록(cache/ch13-latency-gemini.jsonl)의 줄을 질의마다
하나씩(시드 고정) 가져와 더한다. 비용은 질의마다 실제 토큰으로 셈한다.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from ragkit.answer_cache import Entry, ExactCache, SemanticCache
from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR
from ragkit.eval.bootstrap import paired_diff_ci
from ragkit.eval.evalset import load_evalset
from ragkit.facts import squash
from ragkit.generate import Answer, answer_with_citations
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_runs import read_latency_set
from ragkit.labs.ops import (
    LATER, answer_model, correct, embedder, grader, judge_usd, pipeline,
    pipeline_config, record_path, usd_of,
)
from ragkit.labs.ops_rules import STREAM_SEED, THRESHOLDS
from ragkit.labs.techdocs import (
    VERSION_IN_TEXT, VERSIONS, Setup, prepare, version_of,
)
from ragkit.obs import config_hash, p50_p95, read_traces, stage
from ragkit.pipeline import embed_texts
from ragkit.search import normalize

STREAM_CACHE = CACHE_DIR / "ch13-answers-stream.jsonl"
OLD_ANSWERS = CACHE_DIR / "ch12-answers.jsonl"
DRAFT = "techdocs-v1-draft"  # 질의 묶음을 만든 초안(근거 대조용)
SWAP = "-swap"  # 버전만 바꾼 짝의 id 꼬리


@dataclass
class Query:
    id: str  # 질의 묶음 id(k002-v1), 짝은 k002-v1-swap
    question: str
    version: str | None
    vector: np.ndarray | None = None
    answer: Answer | None = None
    usd: dict = field(default_factory=dict)  # 날 → 생성 비용

    @property
    def base(self) -> str:  # 문항 id(k002)
        return self.id.split("-")[0]


@dataclass(frozen=True)
class Cell:
    name: str
    exact: bool = False
    threshold: float | None = None
    by_version: bool = False  # 질문 속 버전을 의미 캐시 키에 넣음


CELLS = (
    Cell("캐시 없음"),
    Cell("정확 일치", True),
    *(Cell(f"정확 + 의미 {t:.2f}", True, t) for t in THRESHOLDS),
)
FIXED = tuple(Cell(f"정확 + 의미 {t:.2f} + 버전 키", True, t, True)
              for t in THRESHOLDS)


# ---- 버전만 바꾼 짝

def other(version: str) -> str:
    return VERSIONS[1 - VERSIONS.index(version)]


def swap_version(question: str) -> str:
    """질문 속 버전 번호만 다른 버전으로 바꾼다('v1.35' → 'v1.36')."""
    def swap(m):
        version = "v" + m.group(1)
        if version not in VERSIONS:
            return m.group(0)
        return m.group(0).replace(m.group(1), other(version)[1:], 1)
    return VERSION_IN_TEXT.sub(swap, question)


def stream_queries() -> list[Query]:
    rows = read_latency_set()
    queries = [Query(r["id"], r["question"], version_of(r["question"]))
               for r in rows]
    twins = [Query(q.id + SWAP, swap_version(q.question), None)
             for q in queries if q.version]
    for t in twins:
        t.version = version_of(t.question)
    return queries + twins


# ---- 질의 벡터와 '캐시가 없었다면 받았을 답'

def attach_vectors(setup: Setup, queries: list[Query]) -> None:
    """질의 묶음은 12장과 같은 묶음으로 보내 캐시를 쓰고, 짝만 새로.
    원 질문은 평가 때처럼 한 문장씩 보낸 벡터로 바꾼다(12장 답과 같은
    청크를 받게. 같은 글도 부를 때마다 벡터가 조금 다르다, 2장)."""
    llm = embedder(setup.log)
    for group in (
        [q for q in queries if not q.id.endswith(SWAP)],
        [q for q in queries if q.id.endswith(SWAP)],
    ):
        texts = [q.question for q in group]
        vectors = normalize(embed_texts(llm, texts, "query"))
        for q, v in zip(group, vectors):
            q.vector = v
    for q in queries:
        if "-" not in q.id:  # 원 질문(k002)
            one = embed_texts(llm, [q.question], "query")
            q.vector = normalize(one)[0]


def attach_answers(setup: Setup, queries: list[Query]) -> None:
    llm = CachedLLM(answer_model("gemini"), STREAM_CACHE, setup.log,
                    (OLD_ANSWERS,))
    p = pipeline(setup)
    log = setup.log
    for q in queries:
        hits = p.search(q.question, q.vector)
        mark = len(log.entries)
        q.answer = answer_with_citations(llm, "json", q.question, hits,
                                         p.titles)
        q.usd = {None: usd_of(log.entries[mark:]),
                 LATER: usd_of(log.entries[mark:], LATER)}


# ---- 칸 하나 흘리기

@dataclass
class Served:
    query: Query
    source: Query | None  # 적중했으면 캐시에 있던 질의
    layer: str | None  # exact·semantic
    similarity: float | None
    lookup_ms: float


def run_cell(cell: Cell, order: list[Query], config: str) -> list[Served]:
    exact = ExactCache(config)
    scope = version_of if cell.by_version else None
    semantic = SemanticCache(cell.threshold or 0.0, config, scope)
    by_id = {q.id: q for q in order}
    out = []
    for q in order:
        start = time.perf_counter()
        found, layer, sim = None, None, None
        if cell.exact:
            found = exact.get(q.question)
            layer = "exact" if found else None
        if found is None and cell.threshold is not None:
            hit = semantic.get(q.question, q.vector)
            if hit:
                found, layer, sim = hit.entry, "semantic", hit.similarity
        if found is None and cell.exact:  # 못 맞히면 만든 답을 넣는다
            exact.put(q.question, Entry(q.id, q.answer))
            if cell.threshold is not None:
                semantic.put(q.question, q.vector, Entry(q.id, q.answer))
        # 0.1ms 단위로 반올림(더 작은 차이는 실행마다 흔들려 뜻이 없다)
        ms = round((time.perf_counter() - start) * 1000, 1)
        source = by_id[found.source] if found else None
        out.append(Served(q, source, layer, sim, ms))
    return out


# ---- 잘못 적중 나누기

def same_text_both(item, docs: dict) -> bool:
    """근거 인용문이 다른 버전 문서에도 글자 그대로 있나."""
    if not item.evidence:
        return False
    for e in item.evidence:
        version, rest = e.doc_id.split("/", 1)
        twin = docs.get(f"{other(version)}/{rest}")
        if twin is None or squash(e.quote) not in squash(twin.text):
            return False
    return True


def kind(s: Served, same: dict[str, bool]) -> str | None:
    """None(맞게 적중·못 맞힘), 다른 문항, 인용 버전 틀림, 내용 틀림."""
    if s.source is None:
        return None
    if s.source.base != s.query.base:
        return "다른 문항"
    if s.source.version == s.query.version:
        return None
    return "인용 버전 틀림" if same[s.query.base] else "내용 틀림"


WRONG = ("다른 문항", "인용 버전 틀림", "내용 틀림")


# ---- 칸 결과

@dataclass
class Result:
    cell: Cell
    served: list[Served]
    kinds: list[str | None]
    correct: dict[str, float]  # 평가 세트 원 질문 id → 정답성
    usd: dict  # 날 → 질문당 비용
    e2e_ms: list[float]

    def hits(self, layer: str | None = None) -> int:
        return sum(s.source is not None and (layer is None or
                                             s.layer == layer)
                   for s in self.served)

    def wrong(self, name: str | None = None) -> int:
        return sum(k is not None and (name is None or k == name)
                   for k in self.kinds)

    def version_wrong(self) -> int:
        return self.wrong("인용 버전 틀림") + self.wrong("내용 틀림")

    def wrong_rate(self) -> float:
        return self.wrong() / len(self.served)


def timing_rows(queries: list[Query]) -> dict[str, dict]:
    """질의마다 기준선 기록 한 줄(시드 고정). 칸마다 같은 줄을 쓴다."""
    rows = read_traces(record_path("gemini"))
    if not rows:
        raise SystemExit("기준선 기록이 없습니다: "
                         f"{record_path('gemini')}\n  먼저 "
                         "uv run python -m ragkit.labs.latency --fresh")
    rng = np.random.default_rng(STREAM_SEED)
    pick = rng.integers(0, len(rows), len(queries))
    return {q.id: rows[i] for q, i in zip(queries, pick)}


def e2e(s: Served, row: dict) -> float:
    """정확 적중은 조회만, 그 밖에는 질의 임베딩부터(의미 캐시도
    벡터가 있어야 찾는다), 못 맞히면 검색·생성까지."""
    if s.layer == "exact":
        return s.lookup_ms
    total = s.lookup_ms + stage(row, "embed")["ms"]
    if s.source is None:
        total += stage(row, "search")["ms"] + stage(row, "generate")["ms"]
    return total


def question_usd(s: Served, row: dict, on: str | None) -> float:
    if s.layer == "exact":
        return 0.0
    embed = stage(row, "embed")["usd"]  # 질의 임베딩(2027년에도 같음)
    if s.source is not None:  # 의미 캐시 적중: 임베딩만
        return embed
    return embed + s.query.usd[on]


def score(cell: Cell, served: list[Served], same: dict, items, jg,
          row_of: dict, seen: dict) -> Result:
    """seen: (문항, 답 글) → 정답성. 칸마다 같은 답을 다시 매기지 않는다."""
    kinds = [kind(s, same) for s in served]
    given = {s.query.id: (s.source or s.query).answer for s in served}
    marks = {}
    with friendly_errors():
        for item in items:
            if not item.answerable:
                continue
            answer = given[item.id]
            key = (item.id, answer.text())
            if key not in seen:
                seen[key] = correct(jg, item, answer)
            marks[item.id] = seen[key]
    usd = {on: float(np.mean([question_usd(s, row_of[s.query.id], on)
                              for s in served]))
           for on in (None, LATER)}
    times = [e2e(s, row_of[s.query.id]) for s in served]
    return Result(cell, served, kinds, marks, usd, times)


# ---- 전체

@dataclass
class Stream:
    setup: Setup
    queries: list[Query]
    order: list[Query]
    same: dict[str, bool]
    config: str


def build(setup: Setup | None = None) -> Stream:
    setup = setup or prepare()
    queries = stream_queries()
    with friendly_errors():
        attach_vectors(setup, queries)
        attach_answers(setup, queries)
    rng = np.random.default_rng(STREAM_SEED)
    order = [queries[i] for i in rng.permutation(len(queries))]
    draft, _ = load_evalset(DRAFT)
    docs = {d.id: d for d in setup.corpus.docs}
    same = {i.id: same_text_both(i, docs) for i in draft}
    config = config_hash(pipeline_config(answer_model("gemini")))
    return Stream(setup, queries, order, same, config)


def measure(stream: Stream, cells=CELLS + FIXED) -> list[Result]:
    jg = grader(stream.setup.log)
    row_of = timing_rows(stream.queries)
    results, seen = [], {}
    for cell in cells:
        served = run_cell(cell, stream.order, stream.config)
        results.append(score(cell, served, stream.same,
                             stream.setup.items, jg, row_of, seen))
    return results


def upper(base: Result, new: Result) -> tuple[float, str]:
    ids = list(base.correct)
    d = paired_diff_ci([base.correct[i] for i in ids],
                       [new.correct[i] for i in ids])
    return d.high, f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"


def describe(stream: Stream) -> None:
    qs = stream.queries
    twins = [q for q in qs if q.id.endswith(SWAP)]
    changed = sorted(i for i, s in stream.same.items() if not s and any(
        q.base == i and q.version for q in qs))
    print(f"[흐름] 질의 묶음 {len(qs) - len(twins)}개 + 버전만 바꾼 짝 "
          f"{len(twins)}개 = {len(qs)}개, 순서 시드 {STREAM_SEED}")
    print(f"[버전마다 내용이 다른 문항] 근거 인용문이 다른 버전 문서에 없는 "
          f"버전 지정 문항 {len(changed)}개: {', '.join(changed)}")


def hit_table(results: list[Result]) -> None:
    n = len(results[0].served)
    print("| 칸 | 적중률 | 정확·의미 | 잘못 적중 | 다른 문항 · 인용 버전 "
          "틀림 · 내용 틀림 | 잘못 적중률 |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r.cell.name} | {r.hits() / n:.1%} | "
              f"{r.hits('exact')} · {r.hits('semantic')} | {r.wrong()} | "
              + " · ".join(str(r.wrong(k)) for k in WRONG)
              + f" | {r.wrong_rate():.1%} |")


def ops_table(results: list[Result]) -> None:
    base = results[0]
    print("| 칸 | 정답성 | 차이(− 캐시 없음) | 질문당 비용 "
          f"(실행일 / {LATER}) | p50 ms | p95 ms |")
    print("|---|---|---|---|---|---|")
    for r in results:
        mean = np.mean(list(r.correct.values()))
        diff = "-" if r is base else upper(base, r)[1]
        p50, p95 = p50_p95(r.e2e_ms)
        print(f"| {r.cell.name} | {mean:.2f} | {diff} | "
              f"${r.usd[None]:.6f} / ${r.usd[LATER]:.6f} | "
              f"{p50:,.0f} | {p95:,.0f} |")


# 12장 검토에서 버전마다 내용이 바뀐 것을 사람이 확인한 표본(이 순서로
# 먼저 찾는다). k165는 v1.35·v1.36의 답이 '안 됨'·'됨'으로 갈린다
SHOWCASE = ("k165", "k131", "k115")


def failure(results: list[Result]) -> None:
    """버전만 다른 질문이 같은 답을 받은 실제 장면 하나. 고치기 전 의미
    캐시 칸(임계값 높은 쪽부터)에서 SHOWCASE 문항 → 다른 '내용 틀림'
    → '인용 버전 틀림' 순으로 처음 나온 것. 없으면 없다고 찍는다."""
    plain = [r for r in results
             if r.cell.threshold is not None and not r.cell.by_version]
    tests = [lambda s, k, b=b: k == "내용 틀림" and s.query.base == b
             for b in SHOWCASE]
    tests += [lambda s, k: k == "내용 틀림",
              lambda s, k: k == "인용 버전 틀림"]
    for test in tests:
        for r in plain:
            for n, (s, k) in enumerate(zip(r.served, r.kinds), 1):
                if test(s, k):
                    show(r, n, s, k)
                    return
    print("[실패 사례] 버전만 다른 짝 사이 적중이 없었습니다")


def show(r: Result, n: int, s: Served, k: str) -> None:
    q, src = s.query, s.source
    print(f"[실패 사례] {r.cell.name} 칸, 흐름 {n}번째 질의({k}, "
          f"문항 {q.base})")
    print(f"  물은 질문({q.version}): {q.question}")
    print(f"  캐시에 있던 질문({src.version}, 유사도 "
          f"{s.similarity:.3f}): {src.question}")
    print(f"  돌려준 답({src.version} 문서로 만든 답): "
          f"{src.answer.text()}")
    print(f"  {q.version} 문서로 만들었다면: {q.answer.text()}")
    fixed = [x for x in FIXED if x.threshold == r.cell.threshold]
    if fixed:
        print(f"  → '{fixed[0].name}' 칸에서는 버전이 달라 서로 비교하지 "
              "않는다(이 질의는 적중하지 않음)")


def main() -> None:
    stream = build()
    describe(stream)
    mark = len(stream.setup.log.entries)
    results = measure(stream)
    print(f"[질의 {len(stream.queries)}개 기준] 적중률 = 적중 ÷ 질의 수, "
          "잘못 적중률 = 잘못 적중 ÷ 질의 수(vCache와 같은 정의)")
    hit_table(results)
    failure(results)
    print(f"[평가 세트] techdocs-v1 원 질문 {len(results[0].correct)}"
          "문항(답 있음)에 실제로 돌려준 답의 정답성, 짝 차이는 "
          "부트스트랩 1,000번·시드 0")
    ops_table(results)
    print("[계산] 지연 = 이 PC에서 잰 캐시 조회 시간 + 기준선 기록에서 "
          "질의마다 시드 0으로 고른 줄의 단계 시간(적중하면 생성·검색을 "
          "건너뜀). 비용 = 질의마다 실제 토큰(정확 적중 0원, 의미 적중은 "
          "질의 임베딩만)")
    now, later = judge_usd(stream.setup.log, mark)
    print(f"[채점 비용(운영 비용에서 뺌)] 처음 매겼다면 ${now:.4f}"
          f"(실행일) / ${later:.4f}({LATER})")
    print_cost(stream.setup.log)


if __name__ == "__main__":
    main()
