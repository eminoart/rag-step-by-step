"""13장 실습이 같이 쓰는 준비: 기준 파이프라인을 추적하며 돌리기.

기준선 = 12장 3부 최종 칸: 벡터 검색(gemini-embedding-2 3,072차원),
structure-500, 버전 필터(질문에 버전이 있으면 그 버전만, 없으면 최신 버전만),
전수 검색, 상위 5개로 답 ③ 구조화 출력. 공급자를 바꿀 때는 생성만
바꾸고 질의 임베딩·검색은 그대로 둔다.

기록(커밋함, 원문 없음): cache/ch13-latency-<공급자>.jsonl은 실제로
불러 잰 트레이스 줄 그대로다. 독자 명령은 이 기록을 다시 보여 준다.
캐시: 질의 임베딩 ch13-embed(.jsonl.gz, 12장 것을 꺼내 씀), 답
ch12-answers(Gemini)·ch13-answers-<공급자>, 채점 ch13-judge.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.config import (
    CACHE_DIR, EMBED_DIM, EMBED_MODEL, GPT_JUDGE_MODEL, JUDGE_MODEL,
    OLLAMA_MODEL,
)
from ragkit.cost import CostEntry, CostLog, estimate_usd, load_prices
from ragkit.eval.evalset import EvalItem
from ragkit.eval.judge import CORRECT, GptLLM, Judge
from ragkit.generate import Answer, answer_with_citations, gen_config
from ragkit.index.flat import FlatIndex
from ragkit.labs.fintech import judge
from ragkit.labs.techdocs import K, K_RUN, Setup, version_of
from ragkit.llm import GeminiLLM, OllamaLLM, Usage
from ragkit.obs import Tracer, UncachedLLM, config_hash
from ragkit.pipeline import Hit, embed_texts
from ragkit.search import normalize

PROVIDERS = ("gemini", "openai", "ollama")
LABEL = {"gemini": "Gemini(기준선)", "openai": "OpenAI",
         "ollama": "Ollama(이 CPU)"}
ANSWER_CACHE = {"gemini": "ch12-answers",  # 12장 기준선 답 그대로
                "openai": "ch13-answers-openai",
                "ollama": "ch13-answers-ollama"}
EMBED_CACHE = CACHE_DIR / "ch13-embed.jsonl.gz"
OLD_EMBED = CACHE_DIR / "ch12-embed.jsonl.gz"
JUDGE_CACHE = "ch13-judge"
LATER = "2027-01-01"  # 단가가 바뀌는 날(두 번째 비용 열)


def record_path(provider: str) -> Path:
    return CACHE_DIR / f"ch13-latency-{provider}.jsonl"


# ---- 모델

def answer_model(provider: str):
    """공급자별 생성 모델. 답 형식(JSON 스키마)은 gen_config가 맞춘다."""
    config = gen_config("json", provider)
    if provider == "openai":  # 6장 두 번째 채점자와 같은 별칭·설정
        return GptLLM(GPT_JUDGE_MODEL, gen_config=config)
    if provider == "ollama":
        return OllamaLLM(OLLAMA_MODEL, gen_config=config)
    return GeminiLLM(gen_config=config)


def answerer(provider: str, log: CostLog, live: bool = False):
    """live면 캐시 없이 부른다(지연 실측). 아니면 응답 캐시."""
    if live:
        return UncachedLLM(answer_model(provider), log)
    path = CACHE_DIR / f"{ANSWER_CACHE[provider]}.jsonl"
    return CachedLLM(answer_model(provider), path, log)


def embedder(log: CostLog, live: bool = False):
    """질의 임베딩. 12장 캐시를 읽기만 하고 새 벡터는 ch13-embed에."""
    if live:
        return UncachedLLM(GeminiLLM(), log)
    return CachedLLM(GeminiLLM(), EMBED_CACHE, log, (OLD_EMBED,),
                     compact=True)


def grader(log: CostLog) -> Judge:
    """6장 judge-v2 그대로. 12장 채점 캐시도 꺼내 쓴다."""
    return judge(log, JUDGE_CACHE, ("ch12-judge",))


# ---- 추적하며 돌리는 파이프라인

def status_of(answer: Answer) -> str:
    if answer.stage == "check":  # 형식 검사에 두 번 걸려 거절로 돌림
        return "check"
    return "refused" if answer.refused else "answered"


@dataclass
class Pipeline:
    setup: Setup
    embed: object  # CachedLLM 또는 UncachedLLM(임베딩)
    llm: object  # CachedLLM 또는 UncachedLLM(생성)
    tracer: Tracer
    index: FlatIndex = field(init=False)

    def __post_init__(self):
        self.index = FlatIndex()
        self.index.add(self.setup.corpus.vectors)
        self.titles = {d.id: d.title for d in self.setup.corpus.docs}
        self.config = config_hash(pipeline_config(self.llm))

    def search(self, question: str, query: np.ndarray) -> list[Hit]:
        keep = self.setup.corpus.keep(version_of(question))
        ids, scores = self.index.search(query, K_RUN, keep)
        chunks = self.setup.corpus.chunks
        return [Hit(chunks[i], float(s))
                for i, s in zip(ids[0], scores[0]) if i >= 0][:K]

    def ask(self, question: str, vector: np.ndarray | None = None):
        """질문 하나를 추적하며 답한다. (답, 트레이스 한 줄)."""
        log = self.llm.costs
        with self.tracer.trace(question, self.config,
                               self.llm.provider) as t:
            with t.span("embed", log):
                fresh = embed_texts(self.embed, [question], "query")
            # 실측 때는 임베딩을 실제로 불러 시간을 재되, 검색에는 캐시
            # 벡터(vector)를 써서 공급자마다 같은 청크를 받게 한다
            query = normalize(fresh)[0] if vector is None else vector
            with t.span("search"):
                hits = self.search(question, query)
            with t.span("generate", log):
                answer = answer_with_citations(
                    self.llm, "json", question, hits, self.titles)
            t.status = status_of(answer)
        return answer, self.tracer.rows[-1]


def pipeline_config(llm) -> dict:
    """트레이스와 정확 일치 캐시 키에 넣는 설정(바뀌면 해시가 바뀜)."""
    return {"embed": EMBED_MODEL, "dim": EMBED_DIM,
            "chunks": "structure-500", "filter": "판 필터",
            "search": "전수", "k": K, "prompt": "json",
            "model": llm.model, "gen_config": llm.gen_config}


def pipeline(setup: Setup, provider: str = "gemini",
             tracer: Tracer | None = None, live: bool = False):
    log = setup.log
    return Pipeline(setup, embedder(log, live),
                    answerer(provider, log, live), tracer or Tracer())


# ---- 비용

def usd_of(entries: list[CostEntry], on: str | None = None) -> float:
    """캐시에서 꺼낸 것도 '처음 불렀다면 얼마'로 센다(토큰 × 단가)."""
    prices = load_prices(on)
    return sum(estimate_usd(e.model, Usage(e.input_tokens,
                                           e.output_tokens), prices)
               for e in entries)


def correct(jg: Judge, item: EvalItem, answer: Answer) -> float:
    """정답성 한 문항(답 있는 문항만 부름). 거절은 0."""
    if answer.refused:
        return 0.0
    return float(jg.correctness(item, answer.text()).label == CORRECT)


def judge_usd(log: CostLog, mark: int) -> tuple[float, float]:
    """mark 뒤에 쌓인 채점 기록의 비용(실행일, 2027-01-01)."""
    rows = [e for e in log.entries[mark:] if e.model == JUDGE_MODEL]
    return usd_of(rows), usd_of(rows, LATER)
