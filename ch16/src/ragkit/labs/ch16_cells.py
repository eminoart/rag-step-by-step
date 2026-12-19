"""16장 칸 준비: 직접(2부 최종) 재생과 LangChain 칸 돌리기·채점.

직접 칸은 7장 ⑤ 칸(= 11장 '2부 최종 = 2부 기본')을 ch07 캐시에서
재생한다. LangChain 칸은 cache/ch16-embed.jsonl.gz(임베딩)·
ch16-answers.jsonl(답)·ch16-judge.jsonl(채점)에 쌓고 재생한다.
"""

import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from ragkit.config import ANSWER_MODEL, CACHE_DIR
from ragkit.cost import estimate_usd, load_prices
from ragkit.eval.bootstrap import Interval, paired_diff_ci
from ragkit.labs.answer_runs import Row
from ragkit.labs.ch16_rules import Settings
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import (
    LATEST, Recipe, Run, answer_run, costs, grade_run, judge,
    metric_values, open_fintech, read_docs, search_run, value_label,
)
from ragkit.llm import Usage
from ragkit.pipeline import Hit

PRICES = load_prices()

EMBED_CACHE = CACHE_DIR / "ch16-embed.jsonl.gz"
ANSWER_CACHE = CACHE_DIR / "ch16-answers.jsonl"
JUDGE_CACHE = "ch16-judge"
JUDGE_REUSE = ("ch07-judge", "ch06-judge")  # 같은 답이면 다시 채점 안 함

INSTALL_HELP = """\
LangChain이 설치되어 있지 않습니다(16장 선택 그룹).
  uv sync --locked --group framework
으로 설치한 뒤 다시 실행하세요."""


@dataclass
class PortRun(Run):
    """LangChain 칸. 답에 넣은 청크 수 k가 칸마다 다르다."""

    k: int = 5
    seconds: float = 0.0  # 색인(나누기·임베딩) 시간

    def hits(self, item) -> list[Hit]:
        return self.ranked[item.id][:self.k]


def need_framework():
    """LangChain 판 모듈을 불러온다. 없으면 설치 안내만 찍고 멈춘다."""
    try:
        from ragkit.framework_port import chain
    except ImportError:
        sys.exit(INSTALL_HELP)
    return chain


def direct() -> Run:
    """직접(2부 최종): 7장 ⑤ 칸을 기록에서 재생(정답성·충실도까지)."""
    log = costs()  # 칸마다 비용 로그를 따로(질문당 비용을 칸별로)
    items, _ = open_fintech()
    run = search_run(LATEST, items, log)
    answer_run(run)
    grade_run(judge(log), run, faith=True)
    return run


def port_run(name: str, settings: Settings, faith: bool) -> PortRun:
    """LangChain 칸 하나: 색인 → 76문항 검색·답 → judge-v2 채점."""
    chain = need_framework()
    log = costs()
    from ragkit.framework_port.chat import JsonlChatCache
    from ragkit.framework_port.documents import is_latest, to_chunk
    from ragkit.framework_port.embeddings import CachedEmbeddings

    items, _ = open_fintech()
    docs = read_docs(LATEST)  # 7장 표 직렬화 읽기(우리 것)
    embeddings = CachedEmbeddings(EMBED_CACHE, log,
                                  prefix=settings.embed_prefix)
    cache = JsonlChatCache(ANSWER_CACHE, log)
    with friendly_errors(), framework_errors():
        start = time.perf_counter()
        port = chain.build(settings, docs, embeddings, cache)
        seconds = time.perf_counter() - start
        pieces = [p for p in port.pieces
                  if not settings.latest_only or is_latest(p)]
        ranked, rows = {}, []
        for item in items:
            found = port.search(item.question)
            ranked[item.id] = [Hit(to_chunk(d), s) for d, s in found]
            a = port.answer(item.question, found)
            rows.append(Row(item, a.text(), a.refused, a.stage,
                            value_label(item, a.text(), a.refused), a))
    run = PortRun(Recipe(name), items, {d.id: d for d in docs},
                  [to_chunk(p) for p in pieces], np.zeros((0, 0)),
                  ranked, log, rows, k=settings.k, seconds=seconds)
    with friendly_errors():
        grade_run(judge(log, JUDGE_CACHE, JUDGE_REUSE), run, faith=faith)
    return run


@contextmanager
def framework_errors():
    """LangChain이 감싼 Gemini 오류를 한 줄 안내로."""
    try:
        yield
    except Exception as e:
        if type(e).__name__.startswith(("GoogleGenerativeAI",
                                        "ChatGoogleGenerativeAI")):
            sys.exit(f"Gemini API 오류(LangChain): {str(e)[:200]}")
        raise


# ---- 짝 차이

def diffs(base: Run, new: Run, metrics) -> dict[str, Interval]:
    """같은 문항끼리 짝지은 차이(new − base) 구간, 지표마다."""
    out = {}
    for m in metrics:
        a, b = metric_values(base, m), metric_values(new, m)
        both = [i for i in b if i in a]
        out[m] = paired_diff_ci([a[i] for i in both], [b[i] for i in both])
    return out


def answer_usd(run: Run) -> float:
    """질문당 답 생성 비용(기록 토큰 × 실행일 단가, 캐시여도 셈).
    질문 임베딩(질문당 약 $0.00001)과 채점은 뺀다."""
    total = sum(estimate_usd(e.model, Usage(e.input_tokens,
                                            e.output_tokens), PRICES)
                for e in run.log.entries
                if e.kind == "generate" and e.model == ANSWER_MODEL)
    return total / len(run.items)


def spent(runs) -> dict:
    """이번 실행에서 실제로 부른 호출 수·돈(캐시는 0)."""
    sums = [r.log.summary() for r in runs]
    return {"api": sum(s["api_calls"] for s in sums),
            "cache": sum(s["cache_hits"] for s in sums),
            "usd": sum(s["usd"] for s in sums)}


def fmt(ci: Interval) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"
