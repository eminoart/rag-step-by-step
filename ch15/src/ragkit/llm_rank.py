"""LLM에게 순위를 매기게 하기(9장, 리랭커 옆에 한 칸만 잰다).

같은 후보에 번호를 붙여 한 번에 보여 주고, 질문과 관련 있는 차례대로
번호 목록을 JSON으로 받는다(5장 구조화 출력과 같은 방식).
JSON이 깨지면 원래 순서를 그대로 쓰고, 돌려받지 못한 번호는 원래
차례로 뒤에 붙인다.
답·토큰·걸린 시간은 cache/ch09-llmrank.jsonl에 남겨 키 없이 재생한다.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

from ragkit.cache import request_key
from ragkit.config import ANSWER_MODEL
from ragkit.cost import CostLog
from ragkit.llm import GeminiLLM, Usage
from ragkit.rerank import append_record, load_records, now
from ragkit.search.hybrid import Ranked

CACHE = Path("cache/ch09-llmrank.jsonl")
SYSTEM = ("너는 검색 결과를 다시 줄 세우는 도우미다. 질문에 답하는 데 "
          "필요한 근거가 든 조각일수록 앞에 둔다. 조각 번호만 쓴다.")
SCHEMA = {
    "type": "object",
    "properties": {"order": {"type": "array",
                             "items": {"type": "integer"}}},
    "required": ["order"],
}


@dataclass(frozen=True)
class Ranking:
    order: list[int]  # 후보 위치(0부터), 관련 있는 차례
    status: str  # 모두(번호를 다 받음)·일부(빠진 번호를 채움)·깨짐
    seconds: float  # API 호출 한 번에 걸린 시간
    usage: Usage


def build_prompt(question: str, texts: list[str]) -> str:
    blocks = "\n\n".join(f"[{n}] {t}" for n, t in enumerate(texts, 1))
    return (f"질문: {question}\n\n조각 {len(texts)}개:\n{blocks}\n\n"
            f"질문과 관련 있는 차례대로 1~{len(texts)} 번호를 "
            "모두 한 번씩 적으세요.")


def parse_order(text: str, n: int) -> tuple[list[int], str]:
    """'{"order": [3, 1, …]}' → [2, 0, …](0부터)와 받은 상태."""
    try:
        raw = json.loads(text)["order"]
    except (ValueError, KeyError, TypeError):
        return list(range(n)), "깨짐"
    if not isinstance(raw, list):
        return list(range(n)), "깨짐"
    order = []
    for x in raw:
        if isinstance(x, int) and 1 <= x <= n and x - 1 not in order:
            order.append(x - 1)
    status = "모두" if len(order) == n == len(raw) else "일부"
    return order + [i for i in range(n) if i not in order], status


class LLMRanker:
    """후보를 한 번에 넘겨 순위를 받는다. 캐시에 있으면 부르지 않는다."""

    def __init__(self, log: CostLog, path: Path = CACHE,
                 llm: GeminiLLM | None = None):
        config = {"response_mime_type": "application/json",
                  "response_json_schema": SCHEMA}
        self.llm = llm or GeminiLLM(ANSWER_MODEL, gen_config=config)
        self.log, self.path = log, path
        self.records = load_records(path)

    def rerank(self, question: str, candidates: Ranked,
               chunks: list) -> tuple[Ranked, Ranking]:
        texts = [chunks[n].text for n, _ in candidates]
        ranking = self.rank(question, texts)
        n = len(candidates)
        # 점수 대신 순위를 거꾸로 센 값(1위가 가장 큼)
        new = [(candidates[i][0], float(n - pos))
               for pos, i in enumerate(ranking.order)]
        return new, ranking

    def rank(self, question: str, texts: list[str]) -> Ranking:
        prompt = build_prompt(question, texts)
        key = request_key({"kind": "llmrank", "model": self.llm.model,
                           "config": self.llm.gen_config,
                           "system": SYSTEM, "prompt": prompt})
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            record = self.call(key, question, prompt)
        usage = Usage(**record["usage"])
        self.log.add("generate", self.llm.model, usage, cached=cached,
                     seconds=0.0 if cached else record["seconds"])
        order, status = parse_order(record["output"], len(texts))
        return Ranking(order, status, record["seconds"], usage)

    def call(self, key: str, question: str, prompt: str) -> dict:
        start = time.perf_counter()
        result = self.llm.generate(prompt, system=SYSTEM)
        record = {
            "key": key, "kind": "llmrank", "model": self.llm.model,
            "input": question[:60], "output": result.text,
            "usage": {"input_tokens": result.usage.input_tokens,
                      "output_tokens": result.usage.output_tokens},
            "finish_reason": result.finish_reason,
            "model_version": result.model_version,
            "seconds": round(time.perf_counter() - start, 3),
            "created_at": now(),
        }
        if result.finish_reason == "STOP":  # 잘린 답은 저장하지 않음
            append_record(self.path, record)
            self.records[key] = record
        return record
