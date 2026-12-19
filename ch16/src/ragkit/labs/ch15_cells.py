"""15장 실습이 같이 쓰는 준비: 다섯 칸을 한 문항씩 돌리고 기록을 읽는다.

칸과 값은 labs/ch15_rules.py에 결과 전에 고정한 것을 쓴다.
  긴 문맥            longctx.answer_long(법령 전문 223조문)
  기본 RAG·그래프 1홉 14장 답·채점·지연 기록 재생(API 0회)
  에이전트(+ 그래프)  agent.run_agent(도구 두세 개)

캐시(키 없이 재생하면 0원)
  긴 문맥 답   cache/ch15-long-1.jsonl ~ -3.jsonl(바퀴마다 한 파일)
  에이전트     cache/ch15-agent.jsonl(키에 바퀴 번호)
  검색어 벡터  cache/ch15-embed.jsonl.gz
  채점         cache/ch15-judge.jsonl(새 칸, 첫 바퀴 답만)
  지연 기록    cache/ch15-latency.jsonl(질문 원문 없이 해시만)
"""

from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np

from ragkit.agent import AgentModel, AgentResult, Toolbox, run_agent
from ragkit.cache import CachedLLM, request_key
from ragkit.config import CACHE_DIR
from ragkit.eval.evalset import EvalItem
from ragkit.labs import ch15_rules as rules
from ragkit.labs import graph_rules as ch14
from ragkit.labs.answer_runs import Row
from ragkit.labs.common import cached_gemini
from ragkit.labs.fintech import answer_llm, grade_row, judge
from ragkit.labs.graph_runs import CellRun, cell_config, run_cell
from ragkit.labs.lawdocs import (
    ANSWER_CACHE as CH14_ANSWERS, JUDGE_CACHE as CH14_JUDGE,
    RECORD as CH14_RECORD, LawSetup, dense_hits, prepare,
)
from ragkit.longctx import answer_long, law_articles
from ragkit.obs import config_hash, question_hash, read_traces
from ragkit.pipeline import Hit, embed_texts

RECORD = CACHE_DIR / "ch15-latency.jsonl"
AGENT_CACHE = CACHE_DIR / "ch15-agent.jsonl"
EMBED_CACHE = "ch15-embed"
JUDGE_CACHE = "ch15-judge"
CELL = {c.name: c for c in rules.CELLS}


def long_cache(run: int) -> str:
    return f"ch15-long-{run + 1}"


def new_config(cell: rules.Cell) -> str:
    """새 칸 트레이스의 설정 해시(칸 이름·도구·멈춤 상수)."""
    return config_hash({
        "cell": cell.name, "tools": list(cell.tools), "k": rules.K,
        "max_tools": rules.MAX_TOOL_CALLS,
        "max_models": rules.MAX_MODEL_CALLS,
        "max_input": rules.MAX_INPUT_TOKENS, "prompt": "json"})


class Remeasure(CachedLLM):
    """지연을 잴 때: 캐시에 있어도 늘 API를 부른다. 파일에는 처음 보는
    요청만 덧붙인다(검색어 벡터가 바퀴마다 겹쳐 쌓이지 않게)."""

    def _get_or_call(self, request, preview, call):
        known = self.records.pop(request_key(request), None)
        self._known = known is not None
        return super()._get_or_call(request, preview, call)

    def _save(self, record):
        if self._known:
            self.records[record["key"]] = record
            return
        super()._save(record)


@dataclass
class Ch15:
    """다섯 칸이 같이 쓰는 것."""

    setup: LawSetup
    articles: list[Hit]  # 긴 문맥 묶음(법 → 영 → 규칙)
    embed: CachedLLM  # 에이전트 검색어 벡터
    agent: AgentModel
    longs: list[CachedLLM] = field(default_factory=list)  # 바퀴마다

    def titles(self) -> dict[str, str]:
        return self.setup.titles()

    def search(self, query: str) -> list[Hit]:
        """search_law: 기준선 검색 그대로(벡터 검색 상위 K개)."""
        vector = embed_texts(self.embed, [query], "query")[0]
        vector = vector / np.linalg.norm(vector)
        return dense_hits(self.setup, vector, rules.K)

    def toolbox(self, cell: rules.Cell) -> Toolbox:
        graph = self.setup.graph if rules.NEIGHBORS in cell.tools else None
        by_id = {h.chunk.doc_id: h for h in self.articles}
        return Toolbox(self.search, by_id, graph, self.titles())


def open_ch15(fresh: bool = False) -> Ch15:
    setup = prepare(concepts=False)
    log = setup.log
    embed = cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)
    if fresh:
        embed = Remeasure(embed.llm, embed.path, log, compact=True)
    ch = Ch15(setup, law_articles(setup.docs), embed,
              AgentModel(AGENT_CACHE, log))
    ch.longs = [answer_llm(log, long_cache(r)) for r in range(rules.RUNS)]
    return ch


# ---- 한 문항

@dataclass
class Result:
    """한 칸·한 문항·한 바퀴의 결과."""

    answer: object  # generate.Answer
    context: list[Hit]
    agent: AgentResult | None = None


def answer_one(ch: Ch15, cell: rules.Cell, item: EvalItem, run: int,
               span=None) -> Result:
    if cell.name == rules.LONG:
        span = span or (lambda name: nullcontext())
        with span("generate"):
            a = answer_long(ch.longs[run], item.question, ch.articles,
                            ch.titles())
        return Result(a, ch.articles)
    box = ch.toolbox(cell)
    result = run_agent(ch.agent, box, item.question, cell.tools, run,
                       span)
    return Result(result.answer, result.context, result)


# ---- 재생: 칸 하나를 CellRun으로(14장 판정 코드와 같은 모양)

def new_cell_run(ch: Ch15, cell: rules.Cell, run: int = rules.SCORED_RUN
                 ) -> tuple[CellRun, dict[str, Result]]:
    setup = ch.setup
    out = CellRun(cell, setup.items, setup.chunks + [
        h.chunk for h in ch.articles], setup.titles())
    results = {}
    for item in setup.items:
        r = answer_one(ch, cell, item, run)
        results[item.id] = r
        out.contexts[item.id] = r.context
        out.rows.append(Row(item, r.answer.text(), r.answer.refused,
                            r.answer.stage, "", r.answer))
    out.traces = [t for t in read_traces(RECORD)
                  if t["config"] == new_config(cell)
                  and t["status"] != "error"]
    return out, results


def replay_cell_run(ch: Ch15, cell: rules.Cell) -> CellRun:
    """기본 RAG·그래프 1홉: 14장 칸을 14장 캐시로 다시 돌린다."""
    old = next(c for c in ch14.CELLS if c.name == cell.replay)
    llm = answer_llm(ch.setup.log, CH14_ANSWERS)
    out = run_cell(ch.setup, old, llm)
    out.traces = [t for t in read_traces(CH14_RECORD)
                  if t["config"] == cell_config(old)]
    out.cell = cell
    return out


def grade_runs(ch: Ch15, runs: list[CellRun]) -> None:
    """새 칸은 ch15-judge, 재생 칸은 14장 채점 캐시로(judge-v2)."""
    log = ch.setup.log
    mine = judge(log, JUDGE_CACHE, ())
    old = judge(log, CH14_JUDGE, ())
    for run in runs:
        jg = old if run.cell.replay else mine
        run.grades = {r.item.id: grade_row(jg, run, r) for r in run.rows}


def all_runs(ch: Ch15, grade: bool = True
             ) -> tuple[list[CellRun], dict[str, dict[str, Result]]]:
    runs, details = [], {}
    for cell in rules.CELLS:
        if cell.replay:
            runs.append(replay_cell_run(ch, cell))
            continue
        run, results = new_cell_run(ch, cell)
        runs.append(run)
        details[cell.name] = results
    if grade:
        grade_runs(ch, runs)
    return runs, details


# ---- 기록 점검

def traced_count(traces: list[dict], item: EvalItem, config: str) -> int:
    """잰 줄 수. 오류로 끝난 줄(키 없음 등)은 세지 않고 다시 잰다."""
    q = question_hash(item.question)
    return sum(t["q_sha"] == q and t["config"] == config
               and t["status"] != "error" for t in traces)


def check_new_traces(runs: list[CellRun], n_items: int) -> None:
    for run in runs:
        if run.cell.replay:
            continue
        if len(run.traces) != n_items * rules.RUNS:
            raise SystemExit(
                f"지연 기록이 모자랍니다: {RECORD} ({run.cell.name} "
                f"{len(run.traces)}줄, 필요 {n_items * rules.RUNS}줄). "
                "키를 넣고 labs.ch15_runs --fresh --run 1~3")


def status_counts(run: CellRun) -> str:
    counts = {"answered": 0, "refused": 0, "check": 0, "error": 0}
    for t in run.traces:
        counts[t["status"]] += 1
    return "·".join(f"{v}" for v in counts.values())
