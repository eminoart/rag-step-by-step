"""10장 실습이 같이 쓰는 준비: 질문 쪽(질의 변환)과 문서 쪽(문맥).

출발점은 2부 기본(벡터 검색, structure-500, 최신 버전만, ③ 읽기, 리랭커
없음)이다. 칸마다 하나만 바꾼다.

  질문 쪽  재작성 1개 / 멀티쿼리 3개를 RRF(k 60)로 / HyDE 가짜 답 1개
  문서 쪽  청크 앞에 문맥 한두 문장을 붙여 다시 임베딩(컨텍스트 검색)
  겹쳐 쓰기  질문 쪽 최고 칸 + 컨텍스트 검색

판정 규칙(passes·choose)은 결과를 보기 전에 정했다(8일차 결정 3).
"""

import re
from dataclasses import dataclass, field

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.config import ANSWER_MODEL
from ragkit.contextualize import contexts, embed_with_context
from ragkit.cost import CostLog, estimate_usd, load_prices
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.fintech import (
    ANSWER_CACHE, JUDGE_CACHE, Run, answer_llm, answer_run, grade_run,
    judge, metric_values,
)
from ragkit.labs.keyword import N_FUSE, RANK_METRICS, Setup, as_run, paired_ci
from ragkit.llm import GeminiLLM, Usage
from ragkit.query import QueryTransformer
from ragkit.search import top_k
from ragkit.search.hybrid import Ranked, rrf

KINDS = {"rewrite": "재작성", "multi": "멀티쿼리", "hyde": "HyDE"}
CONTEXT = "컨텍스트 검색"
BUDGET = 1.0  # 질문당 추가 지연 p95 예산, 초(결정 6과 같은 값)
COST_CAP = 2.0  # 1,000번 물을 때 추가 비용 상한, 달러(이 책의 기준)
PRICE_DAY = "2027-01-01"  # gemini-3.8-flash 단가가 두 배가 되는 날
CONTEXT_CACHE = "ch10-context"
EMBED_CACHE = "ch10-embed"
ANSWERS_10 = "ch10-answers"
JUDGE_10 = "ch10-judge"


@dataclass
class Cell:
    """표의 한 칸: 순위 + 질문마다 더 드는 시간·비용."""

    run: Run
    seconds: list[float]  # 질문당 추가 지연(76문항)
    usd: list[float]  # 질문당 추가 비용(76문항)
    side: str  # 질문 쪽·문서 쪽·둘 다·-
    index_usd: float = 0.0  # 색인 때 한 번 드는 비용(문서 쪽)
    texts: dict = field(default_factory=dict)  # 문항 id → 바꾼 글
    statuses: dict = field(default_factory=dict)  # 문항 id → 상태
    tokens: tuple = (0, 0, 0)  # 바꾸기 입력·출력, 새 글 임베딩(76문항)

    @property
    def name(self) -> str:
        return self.run.recipe.name

    @property
    def p50(self) -> float:
        return float(np.percentile(self.seconds, 50))

    @property
    def p95(self) -> float:
        return float(np.percentile(self.seconds, 95))

    @property
    def per_1000(self) -> float:
        """1,000번 물을 때 더 드는 비용(76문항 평균 × 1,000)."""
        return float(np.mean(self.usd)) * 1000

    @property
    def asks_llm(self) -> bool:
        """질문마다 LLM을 부르는 칸(지연·비용 조건이 붙는다)."""
        return self.side in ("질문 쪽", "둘 다")


# ---- 검색: 벡터 여러 개면 RRF로 합친다

def ranked_by(chunk_vectors: np.ndarray, queries: np.ndarray,
              n: int = N_FUSE) -> Ranked:
    """질문 벡터 하나면 그대로, 여럿이면 각자 상위 n을 RRF(k 60)로."""
    lists = []
    for query in queries:
        scores = chunk_vectors @ query
        lists.append([(int(i), float(scores[i]))
                      for i in top_k(scores, n)])
    return lists[0] if len(lists) == 1 else rrf(lists)


def embedder(log: CostLog) -> CachedLLM:
    """10장 새 벡터(문맥 붙인 청크·바꾼 질문). 7장처럼 줄여 gz로."""
    return cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)


def base_cell(setup: Setup) -> Cell:
    zeros = [0.0] * len(setup.items)
    return Cell(setup.dense, zeros, list(zeros), "-")


# ---- 문서 쪽: 컨텍스트 검색

@dataclass
class ContextIndex:
    added: list[str]  # 청크마다 붙인 문맥
    vectors: np.ndarray  # 문맥을 붙인 청크 벡터(길이 1)
    gen: CostLog  # 문맥 만들기 호출(캐시 재생이어도 토큰은 남음)
    embed: CostLog  # 문맥 붙인 청크 임베딩


def build_context(setup: Setup, log: CostLog) -> ContextIndex:
    """청크 124개에 문맥을 붙여 다시 임베딩한다(색인 때 한 번)."""
    gen_log, embed_log = CostLog(log.path), CostLog(log.path)
    llm = cached_gemini(CONTEXT_CACHE, GeminiLLM(ANSWER_MODEL), gen_log)
    run = setup.dense
    with friendly_errors():
        added = contexts(llm, run.docs, run.chunks)
        vectors = embed_with_context(embedder(embed_log), run.chunks,
                                     added)
    log.entries += gen_log.entries + embed_log.entries  # [비용] 줄에도
    return ContextIndex(added, vectors, gen_log, embed_log)


def context_cell(setup: Setup, index: ContextIndex) -> Cell:
    ranked = {item.id: ranked_by(index.vectors, query[None, :])
              for item, query in zip(setup.items, setup.queries)}
    zeros = [0.0] * len(setup.items)
    cell = Cell(as_run(setup, CONTEXT, ranked), zeros, list(zeros),
                "문서 쪽")
    cell.index_usd = tally(index.gen)["usd"] + tally(index.embed)["usd"]
    return cell


# ---- 질문 쪽: 재작성·멀티쿼리·HyDE

def transform_all(setup: Setup, kind: str, log: CostLog) -> dict:
    """문항 id → Transformed(캐시 재생, 없으면 API)."""
    tf = QueryTransformer(kind, embedder(log), log)
    with friendly_errors():
        return {item.id: tf.transform(item.question)
                for item in setup.items}


def query_cell(setup: Setup, kind: str, done: dict,
               index: ContextIndex | None = None) -> Cell:
    """바꾼 질문으로 찾는다. index를 주면 문맥 붙인 색인에서(겹쳐 쓰기)."""
    chunk_vectors = setup.dense.vectors if index is None else index.vectors
    ranked = {i: ranked_by(chunk_vectors, t.vectors)
              for i, t in done.items()}
    name = KINDS[kind] if index is None else f"{KINDS[kind]} + {CONTEXT}"
    side = "질문 쪽" if index is None else "둘 다"
    cell = Cell(as_run(setup, name, ranked),
                [t.seconds for t in done.values()],
                [t.usd for t in done.values()], side)
    cell.texts = {i: t.texts for i, t in done.items()}
    cell.statuses = {i: t.status for i, t in done.items()}
    ts = done.values()
    cell.tokens = (sum(t.usage.input_tokens or 0 for t in ts),
                   sum(t.usage.output_tokens or 0 for t in ts),
                   sum(t.embed_tokens for t in ts))
    return cell


# ---- 판정(8일차 결정 3, 결과를 보기 전에 정한 규칙)

def rank_ok(base: Run, new: Run) -> tuple[bool, dict]:
    """Hit@1·MRR@10 짝 차이(new − base) 구간 아래 끝이 둘 다 0보다 큼."""
    cis = {m: paired_ci(base, new, m) for m in RANK_METRICS}
    return all(ci.low > 0 for ci in cis.values()), cis


def passes(base: Run, cell: Cell) -> tuple[bool, dict]:
    """순위 조건. 질문마다 LLM을 부르는 칸은 추가 지연 p95 ≤ 1초와
    1,000번당 추가 비용 ≤ $2도. 문서 쪽 색인 비용은 보고만 한다."""
    ok, cis = rank_ok(base, cell.run)
    if cell.asks_llm:
        ok = ok and cell.p95 <= BUDGET and cell.per_1000 <= COST_CAP
    return ok, cis


def mean_of(cell: Cell, metric: str) -> float:
    return float(np.mean(list(metric_values(cell.run, metric).values())))


def best_query(cells: list[Cell]) -> Cell:
    """질문 쪽 최고 칸: Hit@1 평균, 같으면 MRR@10, 같으면 싼 쪽."""
    return max(cells, key=lambda c: (round(mean_of(c, "hit@1"), 6),
                                     round(mean_of(c, "mrr@10"), 6),
                                     -c.per_1000))


def choose(base: Run, singles: list[Cell], both: Cell) -> Cell | None:
    """통과한 칸이 하나면 그 칸. 여럿이면 겹쳐 쓰기가 통과하고 단독
    최고 칸보다 순위 조건을 넘을 때만 겹쳐 쓰기, 아니면 더 싼 칸.
    없으면 None(2부 기본 그대로)."""
    passed = [c for c in singles if passes(base, c)[0]]
    if len(passed) <= 1:
        return passed[0] if passed else None
    top = best_query(passed)
    if passes(base, both)[0] and rank_ok(top.run, both.run)[0]:
        return both
    return min(passed, key=lambda c: (c.per_1000, c.p95))


# ---- 비용 세기(캐시 재생이어도 토큰으로 '처음 돌리면 얼마'를 낸다)

def tally(log: CostLog, on: str | None = None) -> dict:
    """로그의 모든 호출(캐시 포함) 수·토큰·추정 비용."""
    prices = load_prices(on)
    usd = sum(estimate_usd(e.model, Usage(e.input_tokens, e.output_tokens),
                           prices) for e in log.entries)
    return {"calls": len(log.entries),
            "input": sum(e.input_tokens or 0 for e in log.entries),
            "output": sum(e.output_tokens or 0 for e in log.entries),
            "usd": usd}


# ---- 답과 채점(정답성만, 보고만 하고 판정에 쓰지 않음)

def answer_and_grade(run: Run, log: CostLog) -> None:
    llm = answer_llm(log, ANSWERS_10,
                     (ANSWER_CACHE, "ch08-answers", "ch09-answers"))
    answer_run(run, None, llm)
    jg = judge(log, JUDGE_10,
               (JUDGE_CACHE, "ch08-judge", "ch09-judge", "ch06-judge"))
    grade_run(jg, run, faith=False)


# ---- 평가 세트에 짧은 질문·줄임말·이어 묻기가 얼마나 있나

SHORT = 15  # 공백 빼고 이 글자 수 이하면 짧은 질문
ABBREV = re.compile(r"[A-Z]{2,}|주담대|마통|신대|체카")  # 줄임말 꼴
FOLLOW = re.compile(r"^(그럼|그러면|그거|그건)|아까|방금|위에서|그 상품")


def profile(items: list) -> dict[str, list[str]]:
    """규칙(결과 전에 정함)에 걸린 문항 id. 대화체는 4장 style=real."""
    flat = {i.id: i.question.replace(" ", "") for i in items}
    return {
        "짧은 질문": [i.id for i in items if len(flat[i.id]) <= SHORT],
        "줄임말": [i.id for i in items if ABBREV.search(i.question)],
        "이어 묻기": [i.id for i in items if FOLLOW.search(i.question)],
        "대화체": [i.id for i in items if i.tags.get("style") == "real"],
    }
