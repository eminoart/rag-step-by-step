"""5장 실습이 같이 쓰는 준비: 60문항 검색, 안별 답, 임시 측정.

검색은 2·4장 v0 그대로(청크 500/100, 답에는 상위 5개)라 프롬프트만
바뀐다. 답은 cache/ch05-answers.jsonl에 쌓인다. v0 답·질문 벡터는 앞 장
캐시(ch02-rag·ch04-eval·ch04-answers)에서 먼저 찾는다.
임시 측정(6장 채점 전)은 LLM 판정 없이 잰다: 인용 형식, 거절, 4장
사실표 판정. 문항마다 0/1을 매기고 4장 부트스트랩으로 구간을 낸다.
"""

import re
from dataclasses import dataclass

from ragkit.cache import CachedLLM
from ragkit.config import ANSWER_MODEL, LOG_DIR
from ragkit.cost import CostLog
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.eval.evalset import EvalItem
from ragkit.eval.harness import (
    answerable, question_matrix, retrieve, run_config, score_rows,
)
from ragkit.eval.report import make_run
from ragkit.facts import FactTable, load_facts
from ragkit.generate import (
    REFUSAL, Answer, answer_with_citations, gen_config,
)
from ragkit.labs.answer_check import as_question, loose_facts, plain_answer
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.evaluate import EVAL_CACHE, open_evalset
from ragkit.labs.rag import CACHE_NAME, POLICY_DIR
from ragkit.labs.verdict import judge, refused
from ragkit.llm import GeminiLLM
from ragkit.pipeline import (
    Chunk, Doc, Hit, PipelineConfig, answer, embed_chunks, read_docs,
    split_chunks,
)

ANSWER_CACHE = "ch05-answers"
REUSE = (CACHE_NAME, EVAL_CACHE, "ch04-answers")
EVALSET = "policy-v1"
K = 5  # 2·4장 v0와 같이 상위 5개를 답에 넣는다
K_RUN = 10  # 실행 기록의 검색 지표(MRR@10)는 4장처럼 상위 10개로
NAMES = {"v0": "v0(2장 프롬프트)", "instruct": "① 지시만",
         "example": "② 예시 포함", "json": "③ 구조화 출력",
         "json-first": "④ 구조화+결론 먼저"}


@dataclass
class Setup:
    items: list[EvalItem]  # 60문항(답 있음 50, 답 없음 10)
    meta: dict
    ranked: dict[str, list[Hit]]  # 문항 id → 상위 10개
    chunks: list[Chunk]
    docs: dict[str, Doc]
    table: FactTable
    costs: CostLog

    def hits(self, item: EvalItem) -> list[Hit]:
        return self.ranked[item.id][:K]

    def top1(self, item: EvalItem) -> float:
        return self.ranked[item.id][0].score

    def titles(self) -> dict[str, str]:
        return {d.id: d.title for d in self.docs.values()}


def answer_llm(variant: str, costs: CostLog) -> CachedLLM:
    """안에 맞는 생성 설정(③④는 JSON 스키마)을 단 캐시 Gemini."""
    llm = GeminiLLM(gen_config=gen_config(variant))
    return cached_gemini(ANSWER_CACHE, llm, costs, REUSE)


def prepare(evalset: str = EVALSET) -> Setup:
    """평가 세트를 읽고 문항마다 상위 10개를 찾아 둔다."""
    items, meta = open_evalset(evalset)
    costs = CostLog(LOG_DIR / "costs.jsonl")
    llm = answer_llm("instruct", costs)
    docs = {d.id: d for d in read_docs(POLICY_DIR)}
    chunks = split_chunks(list(docs.values()), PipelineConfig())
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        queries = question_matrix(llm, items)
    rankings = retrieve(queries, vectors, chunks, K_RUN)
    ranked = {item.id: hits for item, hits in zip(items, rankings)}
    return Setup(items, meta, ranked, chunks, docs,
                 loose_facts(load_facts()), costs)


# ---- 답 받기

@dataclass(frozen=True)
class Row:
    """한 문항의 결과. 안마다 같은 모양이라 나란히 비교한다."""

    item: EvalItem
    text: str  # 사용자에게 보일 답
    refused: bool
    stage: str | None  # 거절 단계 "score"·"llm"·"check", 답했으면 None
    label: str  # 사실표 판정(답 있음), 답 없음은 "거절"·"답함"
    answer: Answer | None = None  # v0는 None(형식 검사 없음)


def run_variant(
    setup: Setup, variant: str, threshold: float | None = None
) -> list[Row]:
    """한 안으로 60문항에 답하고 판정한다."""
    llm = answer_llm(variant, setup.costs)
    titles = setup.titles()
    rows = []
    with friendly_errors():
        for item in setup.items:
            a = answer_with_citations(llm, variant, item.question,
                                      setup.hits(item), titles, threshold)
            label = judge_row(setup, item, a.text(), a.refused)
            rows.append(Row(item, a.text(), a.refused, a.stage, label, a))
    return rows


def run_v0(setup: Setup) -> list[Row]:
    """2장 프롬프트(인용·거절 규칙 없음) 답. 4장과 같은 캐시 키.

    v0는 거절 문장이 정해져 있지 않아 2장 표현 목록(verdict.refused)
    으로 거절을 본다. 사실이 맞으면 그런 표현이 섞여도 답한 것으로.
    """
    llm = answer_llm("instruct", setup.costs)  # 생성 설정 없음 = v0
    rows = []
    with friendly_errors():
        for item in setup.items:
            text = answer(llm, item.question, setup.hits(item)).text
            label = judge_row(setup, item, text, False)
            no = refused(text) and label not in ("맞음", "결론 어긋남")
            if no or not item.answerable:
                label = "거절" if no else "답함"
            rows.append(Row(item, text, no, "llm" if no else None, label))
    return rows


def with_threshold(
    setup: Setup, rows: list[Row], threshold: float
) -> list[Row]:
    """LLM만 쓴 결과에 점수 거절(검색 점수)을 겹친다. 다시 부르지 않는다.

    점수 거절을 통과한 문항은 임계값이 없을 때와 요청이 같아(캐시 키가 같음)
    답도 같다. 그래서 1위 점수가 낮은 문항만 점수 거절로 바꾸면 된다.
    """
    out = []
    for row in rows:
        if setup.top1(row.item) < threshold:
            skipped = Answer((), True, stage="score")
            row = Row(row.item, REFUSAL, True, "score", "거절", skipped)
        out.append(row)
    return out


# ---- 사실표 판정(4장 answer_check와 같은 규칙, LLM 판정 없음)

MARK = re.compile(r"\[\d+\]")
NOT_READ = "답 안 봄"  # 임계값만 칸: 답 내용은 판정하지 않는다


def judge_row(setup: Setup, item: EvalItem, text: str,
              is_refusal: bool) -> str:
    """판정: 맞음·결론 어긋남·틀림·지어냄·거절·판정 불가.

    '맞음'이어도 예/아니요 질문에서 첫 문장 결론이 기대와 다르면
    '결론 어긋남'(2장에서 사람이 q04·q06을 틀림으로 고친 기준).
    """
    if not item.answerable:
        return "거절" if is_refusal else "답함"
    if is_refusal:
        return "거절"
    if not item.facts:
        return "판정 불가"
    flat = plain_answer(MARK.sub("", text))
    v = judge(as_question(item), flat, setup.table, setup.docs,
              setup.hits(item))
    if v.label == "맞음" and "결론" in v.note:
        return "결론 어긋남"
    if v.label == "모른다고 함":
        return "거절"
    return v.label


# ---- 문항별 0/1과 구간

def row_scores(row: Row) -> dict[str, int]:
    """이 문항에 해당하는 지표만 0/1로(해당 없으면 빠짐).

    format_first·format_final: 인용 형식 지킴(첫 시도·재시도 뒤),
    refuse_no: 답 없음 거절, wrong_refuse: 답 있음 오거절,
    fact_ok: 4장 사실표 판정 '맞음'.
    """
    s = {}
    a = row.answer
    if a is not None and row.stage != "score":  # LLM을 부른 문항만
        s["format_first"] = int(a.retries == 0 and not a.problems)
        s["format_final"] = int(not a.problems)
    if not row.item.answerable:
        s["refuse_no"] = int(row.refused)
        return s
    s["wrong_refuse"] = int(row.refused)
    if row.item.facts and row.label != NOT_READ:
        s["fact_ok"] = int(row.label == "맞음")
    return s


def values(rows: list[Row], metric: str) -> list[int]:
    return [s[metric] for s in map(row_scores, rows) if metric in s]


def count(rows: list[Row], metric: str) -> str:
    v = values(rows, metric)
    return f"{sum(v)}/{len(v)}" if v else "-"


def rate(rows: list[Row], metric: str) -> str:
    """비율 [95% 구간] (4장 bootstrap_ci, 1,000번·시드 0)."""
    v = values(rows, metric)
    if not v:
        return "-"
    ci = bootstrap_ci(v)
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def retries(rows: list[Row]) -> int:
    return sum(r.answer.retries for r in rows if r.answer)


def paired(base: list[Row], new: list[Row], metric: str):
    """같은 문항끼리 짝지은 차이(new − base) 구간(4장 paired_diff_ci)."""
    old = {r.item.id: row_scores(r) for r in base}
    pairs = [(old[r.item.id][metric], s[metric])
             for r, s in zip(new, map(row_scores, new))
             if metric in s and metric in old[r.item.id]]
    a, b = zip(*pairs)
    return paired_diff_ci(a, b)


# ---- 실행 기록: 4장 runs/<평가 세트>/ 형식 + 문항별 답(6장이 읽음)

def make_answer_run(setup: Setup, name: str, rows: list[Row],
                    prompt: str, threshold: float | None) -> dict:
    items = answerable(setup.items)
    rankings = [setup.ranked[i.id] for i in items]
    llm = answer_llm("instruct", setup.costs)
    config = run_config(llm, PipelineConfig()) | {
        "answer_model": ANSWER_MODEL, "prompt": prompt, "top_k": K,
        "threshold": threshold}
    run = make_run(name, score_rows(items, rankings, setup.chunks),
                   setup.meta, config)
    run["answers"] = [answer_record(setup, row) for row in rows]
    return run


def answer_record(setup: Setup, row: Row) -> dict:
    a = row.answer
    hits = setup.hits(row.item)
    record = {
        "id": row.item.id, "answerable": row.item.answerable,
        "type": row.item.tags["type"], "top1": round(hits[0].score, 4),
        "answer": row.text, "refused": row.refused, "stage": row.stage,
        "fact_label": row.label,
        "chunks": [{"n": n, "doc_id": h.chunk.doc_id,
                    "start": h.chunk.start, "end": h.chunk.end}
                   for n, h in enumerate(hits, 1)],
    }
    if a is not None:
        record |= {
            "sentences": [{"text": s.text, "citations": list(s.citations)}
                          for s in a.sentences],
            "citations": a.citations(), "problems": list(a.problems),
            "retries": a.retries,
        }
    return record


def print_costs(setup: Setup) -> None:
    s = setup.costs.summary()
    print(f"[비용] API {s['api_calls']}회, 캐시 {s['cache_hits']}회, "
          f"추정 ${s['usd']:.6f}")
