"""7장 실습이 같이 쓰는 준비: 핀테크 평가 세트, 실험 칸, 검색·답·채점.

실험 칸(Recipe) 하나 = 읽기(parse) + 청크(chunk) + 최신 버전만 검색 여부.
임베딩·답변·채점은 1부 최종 그대로(gemini-embedding-2 3,072차원, 상위
5개, gemini-3.5-flash-lite ③ 구조화 출력, 채점은 6장 judge-v2).
캐시: 임베딩 ch07-embed(.jsonl.gz), 답 ch07-answers, 채점 ch07-judge·ch07-gpt.
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from ragkit import pipeline
from ragkit.cache import CachedLLM
from ragkit.chunk import ChunkConfig, embed_chunks, split
from ragkit.config import (
    ANSWER_MODEL, CACHE_DIR, GPT_JUDGE_MODEL, JUDGE_MODEL, LOG_DIR,
)
from ragkit.cost import CostLog
from ragkit.eval.answer_metrics import Grade, evidence_covered, interval
from ragkit.eval.answer_metrics import scores as answer_scores
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.eval.evalset import (
    EVALSET_DIR, EvalItem, FrozenChangedError, load_evalset,
)
from ragkit.eval.fintech_set import files_hash
from ragkit.eval.harness import (
    answerable, question_matrix, retrieve, score_rows,
)
from ragkit.eval.judge import GptLLM, Judge, frozen_v2
from ragkit.facts import contains
from ragkit.generate import answer_with_citations, gen_config
from ragkit.labs.answer_runs import Row
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.llm import GeminiLLM
from ragkit.parse import ReadConfig, read_folder
from ragkit.pipeline import Hit

FIN_DIR = Path("data/fintech")
FACTS_FILE = Path("data/fintech-facts.toml")
NAME = "fintech-v1"
EMBED_CACHE = "ch07-embed"
ANSWER_CACHE = "ch07-answers"
JUDGE_CACHE = "ch07-judge"
GPT_CACHE = "ch07-gpt"
K = 5  # 답에 넣는 청크 수(1부와 같음)
K_RUN = 10  # 검색 지표는 상위 10개로(MRR@10)
FINAL = "json"  # 1부 최종 = ③ 구조화 출력, LLM만


@dataclass(frozen=True)
class Recipe:
    """실험 칸 하나. read가 None이면 1부 read_docs 그대로."""

    name: str
    read: ReadConfig | None = ReadConfig()
    chunks: ChunkConfig = ChunkConfig()
    latest_only: bool = False  # 같은 문서 번호면 최신 버전만 검색
    images: bool = False  # 표를 그림으로 읽힌 글로 바꿈(labs.tables)


BASELINE = Recipe("① 1부 최종 그대로", None)
PDF_BASIC = Recipe("② + PDF 기본 추출", ReadConfig("basic", False, "rows",
                                                 False))
PARSED = Recipe("③ + 표 직렬화·칸 나누기·잡음 지우기")
STRUCTURE = Recipe("④ + 조항 구조 청킹", chunks=ChunkConfig("structure"))
LATEST = Recipe("⑤ + 최신 버전만 검색", chunks=ChunkConfig("structure"),
                latest_only=True)
LADDER = (BASELINE, PDF_BASIC, PARSED, STRUCTURE, LATEST)


# ---- 평가 세트

def default_evalset() -> str:
    """동결본이 있으면 동결본, 없으면 사람 검토 전 초안."""
    if (EVALSET_DIR / f"{NAME}.jsonl").exists():
        return NAME
    return f"{NAME}-draft"


def open_fintech(name: str | None = None):
    """평가 세트를 읽는다. 문서·사실표 파일이 바뀌었으면 멈춘다."""
    name = name or default_evalset()
    try:
        items, meta = load_evalset(name)
    except FileNotFoundError:
        sys.exit(f"평가 세트를 찾지 못했습니다: {EVALSET_DIR}/{name}.jsonl"
                 "\n  labs.make_fintech_evalset으로 먼저 만드세요.")
    except FrozenChangedError as e:
        sys.exit(str(e))
    if meta.get("files_hash") != files_hash(FIN_DIR, FACTS_FILE):
        sys.exit(f"문서가 평가 세트 {name}을 만들 때와 다릅니다(파일 해시 "
                 "불일치).\n  data/fintech/·fintech-facts.toml을 되돌리거나 "
                 "새 버전으로 다시 만드세요.")
    return items, meta


# ---- 모델(1부 최종과 같은 설정)

def costs() -> CostLog:
    return CostLog(LOG_DIR / "costs.jsonl")


def embed_llm(log: CostLog) -> CachedLLM:
    """임베딩과 질문 벡터. 벡터는 줄여서 저장한다(compact)."""
    return cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)


def answer_llm(log: CostLog, name: str = ANSWER_CACHE,
               reuse: tuple[str, ...] = ()) -> CachedLLM:
    llm = GeminiLLM(gen_config=gen_config(FINAL))
    return cached_gemini(name, llm, log, reuse=reuse)


def judge(log: CostLog, name: str = JUDGE_CACHE,
          reuse: tuple[str, ...] = ("ch06-judge",)) -> Judge:
    """6장 judge-v2 그대로(채점 모델 설정이 같아야 해시가 같다).
    policy-v1을 다시 채점할 때는 6장 채점 캐시도 꺼내 쓴다.
    8장은 name=ch08-judge, reuse=(ch07-judge,)로 새 것만 따로 쌓는다."""
    llm = GeminiLLM(JUDGE_MODEL, gen_config={
        "thinking_config": {"thinking_level": "low"},
        "response_mime_type": "application/json",
    })
    cached = cached_gemini(name, llm, log, reuse=reuse)
    return frozen_v2(Judge(cached))


def gpt_judge(log: CostLog) -> Judge:
    """두 번째 채점자: 6장과 같은 GPT 설정, judge-v1 틀(예시 없음)."""
    llm = GptLLM(GPT_JUDGE_MODEL, gen_config={
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_object"}},
        "store": False,  # 응답 객체를 보관하지 않음(6장과 같음)
    })
    return Judge(CachedLLM(llm, CACHE_DIR / f"{GPT_CACHE}.jsonl", log))


# ---- 한 칸 돌리기: 읽기 → 청크 → 임베딩 → 검색

@dataclass
class Run:
    recipe: Recipe
    items: list[EvalItem]
    docs: dict  # 문서 id → Doc
    chunks: list
    vectors: np.ndarray  # 청크 벡터(길이 1)
    ranked: dict[str, list[Hit]]  # 문항 id → 상위 10개
    log: CostLog
    rows: list[Row] = field(default_factory=list)
    grades: list[Grade] = field(default_factory=list)

    def hits(self, item: EvalItem) -> list[Hit]:
        return self.ranked[item.id][:K]

    def titles(self) -> dict[str, str]:
        return {d.id: d.title for d in self.docs.values()}


def read_docs(recipe: Recipe, page_tables: dict | None = None) -> list:
    if recipe.read is None:
        return pipeline.read_docs(FIN_DIR)  # 1부: md·html만
    return read_folder(FIN_DIR, recipe.read, page_tables)


def make_chunks(recipe: Recipe, docs: list, llm) -> list:
    if recipe.read is None:  # 1부 그대로(메타데이터 없음)
        return pipeline.split_chunks(docs, pipeline.PipelineConfig())
    return split(docs, recipe.chunks, llm)


def latest(chunks: list) -> list[int]:
    """최신 버전 청크의 번호(상태가 superseded인 문서는 뺀다)."""
    return [n for n, c in enumerate(chunks)
            if getattr(c, "meta", {}).get("status") != "superseded"]


def search_run(recipe: Recipe, items: list[EvalItem], log: CostLog,
               page_tables: dict | None = None) -> Run:
    llm = embed_llm(log)
    docs = read_docs(recipe, page_tables)
    with friendly_errors():
        chunks = make_chunks(recipe, docs, llm)
        if recipe.read is None:
            vectors = pipeline.embed_chunks(llm, chunks)
        else:
            vectors = embed_chunks(llm, chunks)
        queries = question_matrix(llm, items)
    if recipe.latest_only:
        keep = latest(chunks)
        chunks, vectors = [chunks[n] for n in keep], vectors[keep]
    rankings = retrieve(queries, vectors, chunks, K_RUN)
    ranked = {i.id: hits for i, hits in zip(items, rankings)}
    return Run(recipe, items, {d.id: d for d in docs}, chunks, vectors,
               ranked, log)


def ask(run: Run, question: str) -> tuple[list[Hit], object]:
    """평가 세트 밖 질문 하나를 그 칸의 색인으로 검색하고 답한다."""
    llm = embed_llm(run.log)
    item = EvalItem("ask", question, "", [], True, {"type": "-"})
    with friendly_errors():
        query = question_matrix(llm, [item])
        hits = retrieve(query, run.vectors, run.chunks, K)[0]
        answer = answer_with_citations(answer_llm(run.log), FINAL,
                                       question, hits, run.titles())
    return hits, answer


# ---- 답과 채점

def answer_run(run: Run, only: set[str] | None = None,
               llm: CachedLLM | None = None) -> list[Row]:
    """1부 최종 답(③ 구조화 출력, 점수 거절 임계값 없음). only면 그 문항만.
    llm을 주면 그 캐시로 답한다(8장은 ch08-answers)."""
    llm = llm or answer_llm(run.log)
    titles = run.titles()
    rows = []
    with friendly_errors():
        for item in run.items:
            if only is not None and item.id not in only:
                continue
            a = answer_with_citations(llm, FINAL, item.question,
                                      run.hits(item), titles)
            rows.append(Row(item, a.text(), a.refused, a.stage,
                            value_label(item, a.text(), a.refused), a))
    run.rows = rows
    return rows


def value_label(item: EvalItem, text: str, refused: bool) -> str:
    """규칙 판정(참고): 기대 값이 답에 있나."""
    if not item.answerable:
        return "거절" if refused else "답함"
    if refused:
        return "거절"
    values = [e.value for e in item.evidence if e.value]
    return "값 있음" if all(contains(text, v) for v in values) else "값 없음"


def block(n: int, hit: Hit, titles: dict[str, str]) -> str:
    """5장 프롬프트와 같은 모양: [번호] 문서 id 제목 + 청크 글."""
    doc = hit.chunk.doc_id
    return f"[{n}] {doc} {titles[doc]}\n{hit.chunk.text}"


def cited(run: Run, row: Row) -> list[tuple[int, Hit]]:
    hits = run.hits(row.item)
    return [(n, hits[n - 1]) for n in row.answer.citations()
            if 1 <= n <= len(hits)]


def grade_row(jg: Judge, run: Run, row: Row, faith: bool = True,
              text: str | None = None) -> Grade:
    """정답성(기대 답 대비) + 충실도(인용 청크 대비) + 인용(규칙).
    text를 주면 그 답을 채점한다(일부러 바꾼 답, labs.fintech_agreement)."""
    item = row.item
    grade = Grade(item.id, item.answerable, row.refused)
    if row.refused:
        return grade
    answer = text or row.text
    if item.answerable:
        v = jg.correctness(item, answer)
        grade.verdict, grade.reason = v.label, v.reason
    sources = cited(run, row)
    if faith:
        titles = run.titles()
        chunks = [block(n, h, titles) for n, h in sources]
        grade.claims = jg.faithfulness(item.question, answer, chunks)
    if item.answerable:
        grade.cite_rule = evidence_covered(
            [h.chunk for _, h in sources], item, run.chunks)
    return grade


def grade_run(jg: Judge, run: Run, faith: bool = True) -> list[Grade]:
    with friendly_errors():
        run.grades = [grade_row(jg, run, row, faith) for row in run.rows]
    return run.grades


# ---- 점수 칸

def search_scores(run: Run, items: list[EvalItem] | None = None):
    """문항별 검색 지표(답 있는 문항만)."""
    items = answerable(items or run.items)
    rankings = [run.ranked[i.id] for i in items]
    return score_rows(items, rankings, run.chunks)


def mean_ci(values: list[float]) -> str:
    if not values:
        return "-"
    ci = bootstrap_ci(values)
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def metric_values(run: Run, metric: str, ids: set[str] | None = None):
    """문항 id 순서를 지킨 {id: 값}(검색 지표 또는 답변 지표)."""
    out = {}
    if metric in ("mrr@10", "hit@1", "recall@5", "ndcg@10"):  # nDCG 9장
        for r in search_scores(run):
            out[r["id"]] = r["scores"][metric]
    else:
        for g in run.grades:
            s = answer_scores(g)
            if metric in s:
                out[g.id] = s[metric]
    if ids is not None:
        out = {i: v for i, v in out.items() if i in ids}
    return out


def paired(base: Run, new: Run, metric: str,
           ids: set[str] | None = None) -> str:
    a, b = metric_values(base, metric, ids), metric_values(new, metric, ids)
    both = [i for i in b if i in a]
    if not both:
        return "-"
    d = paired_diff_ci([a[i] for i in both], [b[i] for i in both])
    return f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"


def tagged(items: list[EvalItem], tag: str) -> set[str]:
    """태그별 문항 id: 표 근거·조항 번호·개정 충돌·다중 홉."""
    key = {"표 근거": "table", "조항 번호": "article", "다중 홉": "hops"}
    if tag == "개정 충돌":
        return {i.id for i in items if i.tags["type"] == tag}
    return {i.id for i in items if i.tags.get(key[tag])}


def answer_rate(grades: list[Grade], metric: str, ids=None) -> str:
    chosen = [g for g in grades if ids is None or g.id in ids]
    ci = interval(chosen, metric)
    return "-" if ci is None else f"{ci.mean:.2f} [{ci.low:.2f}, " \
                                  f"{ci.high:.2f}]"


def chunk_stats(run: Run) -> str:
    lengths = [len(c.text) for c in run.chunks]
    return f"청크 {len(lengths)}개, 평균 {np.mean(lengths):.0f}자"


def print_cost(log: CostLog) -> None:
    s = log.summary()
    print(f"[비용] API {s['api_calls']}회, 캐시 {s['cache_hits']}회, "
          f"추정 ${s['usd']:.6f}")


def with_chunks(recipe: Recipe, method: str, size: int,
                overlap: int) -> Recipe:
    name = ChunkConfig(method, size, overlap).name()
    return replace(recipe, name=name,
                   chunks=ChunkConfig(method, size, overlap))
