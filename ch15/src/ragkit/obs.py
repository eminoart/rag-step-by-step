"""추적(13장): 질문 하나 = 트레이스 한 줄(JSONL), 단계마다 스팬 하나.

한 줄에 남기는 것: trace_id, 질문 해시·길이, 파이프라인 설정 해시,
공급자, 결과 상태, 캐시 적중, 끝에서 끝까지 걸린 시간·비용, 그리고
단계(질의 임베딩·검색·생성)마다 시간·모델·토큰·API 호출 수·비용.
질문 원문은 기본으로 남기지 않는다(keep_text=True일 때만).
토큰과 비용은 CostLog에 그 단계 동안 쌓인 기록에서 가져온다.
"""

import hashlib
import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ragkit.cost import CostEntry, CostLog, estimate_usd
from ragkit.llm import LLM, Embeddings, EmbedTask, Generation, Usage

FAILED = ("check", "error")  # 다시 재생해 볼 상태


def question_hash(question: str) -> str:
    """원문 대신 남기는 질문 지문(sha256 앞 16자리).
    예제라 소금 없이 해시한다. 실무에서는 비밀 키로 HMAC."""
    return hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]


def config_hash(config: dict) -> str:
    text = json.dumps(config, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass
class Span:
    """단계 하나. 검색처럼 API가 없는 단계는 시간만 남는다."""

    name: str
    ms: float = 0.0
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0  # 실제 API 호출 수(재시도 포함)
    cached: int = 0  # 응답 캐시에서 꺼낸 수
    usd: float = 0.0  # 실행일 단가
    cached_tokens: int = 0  # 15장: 서버 암묵 캐시 입력(보고만)

    def add(self, entries: list[CostEntry]) -> None:
        for e in entries:
            self.model = self.model or e.model
            if e.cached:
                self.cached += 1
                continue
            self.calls += 1
            self.input_tokens += e.input_tokens or 0
            self.output_tokens += e.output_tokens or 0
            self.cached_tokens += e.cached_tokens
            self.usd += e.usd


@dataclass
class Trace:
    q_sha: str
    q_len: int
    config: str  # 파이프라인 설정 해시
    provider: str
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    at: str = ""
    status: str = "answered"  # answered·refused·check·error
    cache: str | None = None  # 적중한 캐시 층: exact·semantic
    ms: float = 0.0
    usd: float = 0.0
    error: str | None = None
    question: str | None = None  # keep_text일 때만
    spans: list[Span] = field(default_factory=list)

    @contextmanager
    def span(self, name: str, costs: CostLog | None = None):
        mark = len(costs.entries) if costs else 0
        span = Span(name)
        start = time.perf_counter()
        try:
            yield span
        finally:
            span.ms = round((time.perf_counter() - start) * 1000, 3)
            if costs is not None:
                span.add(costs.entries[mark:])
            span.usd = round(span.usd, 8)
            self.spans.append(span)


class Tracer:
    """트레이스를 path(JSONL)에 한 줄씩 덧붙인다. path가 None이면
    메모리에만 모은다(rows)."""

    def __init__(self, path: Path | None = None, keep_text: bool = False):
        self.path = path
        self.keep_text = keep_text
        self.rows: list[dict] = []

    @contextmanager
    def trace(self, question: str, config: str, provider: str):
        t = Trace(question_hash(question), len(question), config,
                  provider, at=_now())
        if self.keep_text:
            t.question = question
        start = time.perf_counter()
        try:
            yield t
        except BaseException as e:  # 키 없음(SystemExit)도 남긴다
            t.status, t.error = "error", type(e).__name__
            raise
        finally:
            t.ms = round((time.perf_counter() - start) * 1000, 3)
            t.usd = round(sum(s.usd for s in t.spans), 8)
            self._write(asdict(t))

    def _write(self, row: dict) -> None:
        if row["question"] is None:
            del row["question"]  # 원문을 안 남길 때는 칸도 없다
        self.rows.append(row)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_traces(path: Path) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def stage(row: dict, name: str) -> dict:
    """트레이스 한 줄에서 단계 하나(없으면 빈 칸)."""
    found = [s for s in row["spans"] if s["name"] == name]
    return found[0] if found else {"ms": 0.0, "usd": 0.0}


def p50_p95(values: list[float]) -> tuple[float, float]:
    p50, p95 = np.percentile(values, [50, 95])
    return float(p50), float(p95)


def usd_on(row: dict, prices: dict) -> float:
    """그 줄의 토큰을 다른 날 단가로 다시 셈한다(2027-01-01 열)."""
    total = 0.0
    for s in row["spans"]:
        if s.get("model") and s.get("calls"):
            usage = Usage(s["input_tokens"], s["output_tokens"])
            total += estimate_usd(s["model"], usage, prices)
    return total


class UncachedLLM:
    """응답 캐시 없이 부르되 비용 로그에는 남긴다(지연 실측용).

    CachedLLM과 같은 모양이라 answer_with_citations에 그대로 넣는다.
    attempt(재시도 번호)는 캐시 키에만 쓰는 값이라 여기서는 버린다.
    """

    def __init__(self, llm: LLM, costs: CostLog):
        self.llm = llm
        self.costs = costs
        self.model = llm.model
        self.embed_model = llm.embed_model
        self.gen_config = llm.gen_config
        self.embed_dim = llm.embed_dim
        self.provider = getattr(llm, "provider", "gemini")

    def generate(self, prompt: str, *, system: str | None = None,
                 attempt: int = 0) -> Generation:
        start = time.perf_counter()
        result = self.llm.generate(prompt, system=system)
        self.costs.add("generate", self.model, result.usage,
                       cached=False, seconds=time.perf_counter() - start)
        return result

    def embed(self, texts: list[str], *,
              task: EmbedTask = "document") -> Embeddings:
        start = time.perf_counter()
        result = self.llm.embed(texts, task=task)
        self.costs.add("embed", self.embed_model, result.usage,
                       cached=False, seconds=time.perf_counter() - start)
        return result

    def embed_text(self, text: str, task: EmbedTask) -> str:
        return self.llm.embed_text(text, task)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
