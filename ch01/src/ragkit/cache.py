"""응답 캐시: 같은 요청이면 API 대신 저장한 답을 돌려준다.

파일 하나 = 장·용도 하나(예: cache/ch01-ask.jsonl).
한 줄 = 요청 하나(해시·모델·입력 요약·출력·토큰·시각).
"""

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from ragkit.cost import CostLog
from ragkit.llm import LLM, Embeddings, EmbedTask, Generation, Usage

PREVIEW_CHARS = 60  # 입력 요약 길이


def request_key(request: dict) -> str:
    """요청 내용이 같으면 같은 해시가 나온다."""
    text = json.dumps(request, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedLLM:
    """LLM을 감싸 캐시와 비용 로그를 붙인다. 쓰는 법은 LLM과 같다."""

    def __init__(self, llm: LLM, path: Path, costs: CostLog | None = None):
        self.llm = llm
        self.model = llm.model
        self.embed_model = llm.embed_model
        self.path = path
        self.costs = costs or CostLog()
        self.records = self._load()

    def generate(
        self, prompt: str, *, system: str | None = None, attempt: int = 0
    ) -> Generation:
        # attempt: 같은 질문을 여러 번 받아 볼 때 몇 번째인지(키에만 쓰임)
        request = {
            "kind": "generate", "model": self.model,
            "system": system, "prompt": prompt, "attempt": attempt,
        }

        def call():
            result = self.llm.generate(prompt, system=system)
            return result.text, result.usage

        text, usage = self._get_or_call(request, prompt, call)
        return Generation(text, self.model, usage)

    def embed(
        self, texts: list[str], *, task: EmbedTask = "document"
    ) -> Embeddings:
        request = {
            "kind": "embed", "model": self.embed_model,
            "task": task, "texts": texts,
        }

        def call():
            result = self.llm.embed(texts, task=task)
            return result.vectors, result.usage

        vectors, usage = self._get_or_call(request, " / ".join(texts), call)
        return Embeddings(vectors, self.embed_model, usage)

    def _get_or_call(self, request: dict, preview: str, call):
        """캐시에 있으면 꺼내고, 없으면 call()로 API를 불러 저장한다."""
        key = request_key(request)
        start = time.perf_counter()
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            output, usage = call()
            record = self._save(key, request, preview, output, usage)
        usage = Usage(**record["usage"])
        self.costs.add(
            request["kind"], request["model"], usage,
            cached=cached, seconds=time.perf_counter() - start,
        )
        return record["output"], usage

    def _save(self, key, request, preview, output, usage: Usage) -> dict:
        record = {
            "key": key,
            "kind": request["kind"],
            "model": request["model"],
            "input": preview[:PREVIEW_CHARS],
            "output": output,
            "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
            },
            "created_at": _now(),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[key] = record
        return record

    def _load(self) -> dict[str, dict]:
        if not self.path.exists():
            return {}
        records = {}
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    records[record["key"]] = record
        return records


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
