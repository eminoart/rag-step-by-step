"""질문 고쳐 묻기(10장): 재작성·멀티쿼리·HyDE.

  rewrite  질문을 검색에 알맞은 한 문장으로 고쳐 쓴다(1개)
  multi    같은 뜻을 다르게 묻는 검색 질문 3개 → 결과를 RRF로 합친다
  hyde     질문에 답하는 '가짜 답' 한 단락을 쓰게 하고 그 글로 찾는다

셋 다 질문마다 LLM을 한 번 더 부르고, 새로 생긴 글을 임베딩한다.
그래서 질문마다 지연과 비용이 붙는다. 새 글 임베딩은 원 질문 임베딩을
대신하므로 추가 지연에는 바꾸기 호출 왕복만 센다(비용은 둘 다 셈).
바꾼 글·토큰·걸린 시간(두 호출 따로)은 cache/ch10-query.jsonl에 남겨
키 없이 재생한다. 벡터는 cache/ch10-embed.jsonl.gz에 둔다.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragkit.cache import CachedLLM, request_key
from ragkit.config import ANSWER_MODEL
from ragkit.cost import CostLog, estimate_usd, load_prices
from ragkit.llm import EmbedTask, GeminiLLM, Usage
from ragkit.rerank import append_record, load_records, now
from ragkit.search import normalize

CACHE = Path("cache/ch10-query.jsonl")
N_MULTI = 3  # 멀티쿼리 수

REWRITE = ("너는 은행 문서 검색을 돕는다. 사용자 질문을 문서에서 찾기 "
           "좋은 질문 한 문장으로 고쳐 쓴다. 질문에 없는 상품 이름이나 "
           "숫자는 더하지 않는다. 고친 질문만 쓴다.")
MULTI = ("너는 은행 문서 검색을 돕는다. 사용자 질문과 뜻이 같은 검색 "
         f"질문 {N_MULTI}개를 서로 다른 말로 쓴다. 질문에 없는 상품 "
         "이름이나 숫자는 더하지 않는다.")
HYDE = ("너는 은행 상품 문서를 쓰는 사람이다. 질문에 답하는 문서의 한 "
        "단락을 세 문장 안팎으로 쓴다. 정확한 내용을 몰라도 실제 문서처럼 "
        "쓴다. 단락만 쓴다.")
SCHEMA = {
    "type": "object",
    "properties": {"queries": {"type": "array",
                               "items": {"type": "string"}}},
    "required": ["queries"],
}


@dataclass(frozen=True)
class Kind:
    name: str  # rewrite·multi·hyde
    system: str
    task: EmbedTask  # 새 글을 임베딩할 때 붙이는 접두어 쪽
    config: dict  # 생성 설정


KINDS = {
    "rewrite": Kind("rewrite", REWRITE, "query", {}),
    "multi": Kind("multi", MULTI, "query", {
        "response_mime_type": "application/json",
        "response_json_schema": SCHEMA}),
    # 가짜 답은 '문서'처럼 임베딩한다(문서끼리 견주는 HyDE 원래 방식)
    "hyde": Kind("hyde", HYDE, "document", {}),
}


@dataclass(frozen=True)
class Transformed:
    texts: list[str]  # 검색에 쓸 글(재작성 1·멀티 3·HyDE 1)
    vectors: np.ndarray  # 길이 1 벡터, texts 차례
    seconds: float  # 질문당 추가 지연: 바꾸기 호출 왕복
    usd: float  # 질문당 추가 비용(바꾸기 + 임베딩)
    status: str  # 그대로·깨짐(멀티쿼리 JSON이 깨지면 원 질문 하나)
    usage: Usage  # 바꾸기 호출 토큰
    embed_tokens: int  # 새 글 임베딩 토큰


def build_prompt(kind: str, question: str) -> str:
    if kind == "multi":
        return f"질문: {question}\n\n검색 질문 {N_MULTI}개를 만드세요."
    return f"질문: {question}"


def parse_texts(kind: str, output: str,
                question: str) -> tuple[list[str], str]:
    """LLM 답 → 검색에 쓸 글 목록과 상태."""
    if kind != "multi":
        text = " ".join(output.split())
        return ([text], "그대로") if text else ([question], "깨짐")
    try:
        raw = json.loads(output)["queries"]
    except (ValueError, KeyError, TypeError):
        return [question], "깨짐"
    texts = [" ".join(q.split()) for q in raw
             if isinstance(q, str) and q.strip()]
    if not texts:
        return [question], "깨짐"
    return texts[:N_MULTI], "그대로"


class QueryTransformer:
    """질문 하나를 바꾸고 새 글의 벡터를 낸다. 캐시에 있으면 재생."""

    def __init__(self, kind: str, embedder: CachedLLM, log: CostLog,
                 path: Path = CACHE, llm: GeminiLLM | None = None):
        self.kind = KINDS[kind]
        self.llm = llm or GeminiLLM(ANSWER_MODEL,
                                    gen_config=self.kind.config)
        self.embedder, self.log, self.path = embedder, log, path
        self.records = load_records(path)
        self.prices = load_prices()

    def transform(self, question: str) -> Transformed:
        prompt = build_prompt(self.kind.name, question)
        key = request_key({"kind": self.kind.name, "model": self.llm.model,
                           "config": self.llm.gen_config,
                           "system": self.kind.system, "prompt": prompt,
                           "embed_dim": self.embedder.embed_dim})
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            record = self.call(key, question, prompt)
        self.log.add("generate", self.llm.model, Usage(**record["usage"]),
                     cached=cached, seconds=0.0 if cached else
                     record["seconds"])
        texts, status = parse_texts(self.kind.name, record["output"],
                                    question)
        vectors = self.embedder.embed(texts, task=self.kind.task).vectors
        # 새 글 임베딩은 원 질문 임베딩을 대신하므로 더하지 않는다
        return Transformed(texts, normalize(np.array(vectors)),
                           record["seconds"], self.usd(record), status,
                           Usage(**record["usage"]),
                           record["embed_tokens"] or 0)

    def call(self, key: str, question: str, prompt: str) -> dict:
        """바꾸기 호출과 새 글 임베딩을 실제로 하고 시간을 잰다."""
        start = time.perf_counter()
        result = self.llm.generate(prompt, system=self.kind.system)
        seconds = time.perf_counter() - start
        texts, _ = parse_texts(self.kind.name, result.text, question)
        start = time.perf_counter()
        embedded = self.embedder.embed(texts, task=self.kind.task)
        embed_seconds = time.perf_counter() - start
        record = {
            "key": key, "kind": self.kind.name, "model": self.llm.model,
            "input": question[:60], "output": result.text,
            "usage": {"input_tokens": result.usage.input_tokens,
                      "output_tokens": result.usage.output_tokens},
            "embed_tokens": embedded.usage.input_tokens,
            "finish_reason": result.finish_reason,
            "model_version": result.model_version,
            "seconds": round(seconds, 3),
            "embed_seconds": round(embed_seconds, 3),
            "created_at": now(),
        }
        if result.finish_reason == "STOP":  # 잘린 답은 저장하지 않음
            append_record(self.path, record)
            self.records[key] = record
        return record

    def usd(self, record: dict) -> float:
        gen = estimate_usd(self.llm.model, Usage(**record["usage"]),
                           self.prices)
        embed = estimate_usd(self.embedder.embed_model,
                             Usage(record["embed_tokens"]), self.prices)
        return gen + embed
