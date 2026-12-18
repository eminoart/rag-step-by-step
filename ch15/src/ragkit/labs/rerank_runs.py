"""9장 실습이 같이 쓰는 준비: 하이브리드 RRF 후보 → 다시 고르기.

2부 기본 검색은 뜻 검색이다(8장 결정 4 결과). 리랭커의 후보 풀은
하이브리드 RRF(k 60, 8장과 같음) 상위 10·20·50이다. 후보 100은
청크 124개의 80%라 '넓게 찾고 좁게 고르기'가 되지 않아 뺀다.
점수는 8장과 같은 평가 세트·같은 짝지은 부트스트랩으로 잰다.
"""

import time
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from ragkit.cost import estimate_usd, load_prices
from ragkit.labs.fintech import ANSWER_CACHE, JUDGE_CACHE, Run, answer_llm
from ragkit.labs.fintech import answer_run, grade_run, judge
from ragkit.labs.keyword import (
    FUSE_WITH, RANK_METRICS, Setup, as_run, bm25_index, bm25_ranked,
    dense_ranked, paired_ci, rrf_ranked,
)
from ragkit.search.bm25 import tokenize
from ragkit.search.hybrid import Ranked, rrf

POOLS = (10, 20, 50)  # 후보 수
LLM_POOL = 20  # LLM 순위 칸의 후보 수(결정 7)
BUDGET = 1.0  # 질문당 추가 지연 예산, 초(결정 6 기본값)
ANSWERS_9 = "ch09-answers"
JUDGE_9 = "ch09-judge"


@dataclass
class Cell:
    """표의 한 칸: 다시 고른 순위 + 질문마다 걸린 시간."""

    run: Run
    seconds: list[float]  # 질문당 추가 지연(76문항)
    device: str
    usd: float = 0.0  # 76문항 추정 비용(LLM 칸만)
    statuses: Counter = field(default_factory=Counter)  # LLM 응답 상태

    @property
    def name(self) -> str:
        return self.run.recipe.name

    @property
    def p50(self) -> float:
        return float(np.percentile(self.seconds, 50))

    @property
    def p95(self) -> float:
        return float(np.percentile(self.seconds, 95))


def candidates(setup: Setup) -> dict[str, Ranked]:
    """8장 하이브리드 RRF: 뜻 상위 50 + BM25 상위 50을 섞은 순위."""
    return rrf_ranked(dense_ranked(setup), bm25_ranked(setup, FUSE_WITH))


def pool_cell(setup: Setup, pool: dict[str, Ranked], n: int) -> Cell:
    """다시 고르지 않은 RRF 상위 n(지연 0)."""
    ranked = {i: r[:n] for i, r in pool.items()}
    run = as_run(setup, f"RRF 후보 {n} 그대로", ranked)
    return Cell(run, [0.0] * len(setup.items), "-")


def rerank_cell(setup: Setup, pool: dict[str, Ranked], ranker,
                n: int, name: str) -> Cell:
    """후보 n개를 ranker로 다시 고른다(크로스 인코더 또는 LLM)."""
    chunks, ranked, seconds = setup.dense.chunks, {}, []
    usd, statuses, device = 0.0, Counter(), "-"
    prices = load_prices()
    for item in setup.items:
        new, info = ranker.rerank(item.question, pool[item.id][:n], chunks)
        ranked[item.id] = new
        seconds.append(info.seconds)
        if hasattr(info, "usage"):  # LLM 칸
            usd += estimate_usd(ranker.llm.model, info.usage, prices)
            statuses[info.status] += 1
            device = "Gemini API"
        else:
            device = info.device
    return Cell(as_run(setup, name, ranked), seconds, device, usd,
                statuses)


def candidate_seconds(setup: Setup) -> list[float]:
    """후보 만들기에 더 드는 시간(BM25 + RRF, 질문마다 이 장비에서 잼).
    뜻 검색은 리랭커가 없어도 하므로 뺀다."""
    index = bm25_index(setup.dense.chunks, FUSE_WITH)
    dense = dense_ranked(setup)
    out = []
    for item in setup.items:
        start = time.perf_counter()
        keyword = index.search(tokenize(item.question, FUSE_WITH), 50)
        rrf([dense[item.id], keyword])
        out.append(time.perf_counter() - start)
    return out


def ci_text(ci) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"


# ---- 판정(결정 6, 결과를 보기 전에 정한 규칙)

def passes(base: Run, cell: Cell) -> tuple[bool, dict]:
    """Hit@1·MRR@10 짝 차이 구간의 아래 끝이 둘 다 0보다 크고,
    질문당 추가 지연 p95가 예산(1초) 안이면 통과."""
    cis = {m: paired_ci(base, cell.run, m) for m in RANK_METRICS}
    better = all(ci.low > 0 for ci in cis.values())
    return better and cell.p95 <= BUDGET, cis


def choose_reranker(base: Run, cells: list[Cell]) -> Cell | None:
    """통과한 칸 중 지연(p95)이 가장 작은 칸. 없으면 None(리랭커 없음)."""
    passed = [c for c in cells if passes(base, c)[0]]
    return min(passed, key=lambda c: c.p95) if passed else None


# ---- 답과 채점(정답성만, 보고만 하고 판정에 쓰지 않음)

def answer_and_grade(run: Run, log) -> None:
    llm = answer_llm(log, ANSWERS_9, (ANSWER_CACHE, "ch08-answers"))
    answer_run(run, None, llm)
    jg = judge(log, JUDGE_9, (JUDGE_CACHE, "ch08-judge", "ch06-judge"))
    grade_run(jg, run, faith=False)
