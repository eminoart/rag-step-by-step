"""응답 캐시: 같은 요청이면 API 대신 저장한 답을 돌려준다.

파일 하나 = 장·용도 하나(예: cache/ch02-rag.jsonl).
한 줄 = 요청 하나(해시·모델·입력 요약·출력·토큰·끝난 이유·시각).
키에는 실제로 보내는 것을 모두 넣는다: 생성 설정, 접두어를 붙인
최종 글, 임베딩 차원. 하나라도 바뀌면 새 요청이다.
reuse로 앞 장 캐시 파일을 주면 읽기만 한다(새 답은 path에만 쓴다).
compact=True면 벡터를 float16 base64 글로 줄여 저장한다(7장, 파일이
약 7분의 1. 키는 같고, 읽을 때 되돌린다).
경로가 .gz로 끝나면 gzip으로 읽고 쓴다(줄 형식은 같다. 7장 임베딩).
"""

import base64
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ragkit.cost import CostLog
from ragkit.llm import LLM, Embeddings, EmbedTask, Generation, Usage

PREVIEW_CHARS = 60  # 입력 요약 길이


def request_key(request: dict) -> str:
    """요청 내용이 같으면 같은 해시가 나온다."""
    text = json.dumps(request, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class CachedLLM:
    """LLM을 감싸 캐시와 비용 로그를 붙인다. 쓰는 법은 LLM과 같다."""

    def __init__(
        self, llm: LLM, path: Path, costs: CostLog | None = None,
        reuse: tuple[Path, ...] = (), compact: bool = False,
    ):
        self.llm = llm
        self.provider = getattr(llm, "provider", "gemini")  # 13장
        self.model = llm.model
        self.embed_model = llm.embed_model
        self.gen_config = llm.gen_config
        self.embed_dim = llm.embed_dim
        self.path = path
        self.compact = compact
        self.costs = costs or CostLog()
        self.records = {}
        for old in reuse:  # 키가 요청 해시라 파일을 섞어 찾아도 안전하다
            self.records |= _load(old)
        self.records |= _load(path)

    def generate(
        self, prompt: str, *, system: str | None = None, attempt: int = 0
    ) -> Generation:
        request = self._generate_request(prompt, system, attempt)

        def call():
            result = self.llm.generate(prompt, system=system)
            extra = {
                "finish_reason": result.finish_reason,
                "model_version": result.model_version,
            }
            return result.text, result.usage, extra

        record = self._get_or_call(request, prompt, call)
        return Generation(
            record["output"], self.model, Usage(**record["usage"]),
            record["finish_reason"], record["model_version"],
        )

    def embed(
        self, texts: list[str], *, task: EmbedTask = "document"
    ) -> Embeddings:
        request = {
            "kind": "embed", "model": self.embed_model,
            "dim": self.llm.embed_dim,
            "texts": [self.llm.embed_text(t, task) for t in texts],
        }

        def call():
            result = self.llm.embed(texts, task=task)
            vectors = result.vectors
            if self.compact:
                vectors = [pack(v) for v in vectors]
            return vectors, result.usage, {}

        record = self._get_or_call(request, " / ".join(texts), call)
        usage = Usage(**record["usage"])
        vectors = [unpack(v) if isinstance(v, str) else v
                   for v in record["output"]]
        return Embeddings(vectors, self.embed_model, usage)

    def embed_text(self, text: str, task: EmbedTask) -> str:
        return self.llm.embed_text(text, task)

    def knows(
        self, prompt: str, *, system: str | None = None, attempt: int = 0
    ) -> bool:
        """이 생성 요청의 답이 캐시에 있는가(부르기 전 비용 미리 보기)."""
        request = self._generate_request(prompt, system, attempt)
        return request_key(request) in self.records

    def _generate_request(
        self, prompt: str, system: str | None, attempt: int
    ) -> dict:
        # attempt: 같은 질문을 여러 번 받아 볼 때 몇 번째인지(키에만 쓰임)
        return {
            "kind": "generate", "model": self.model,
            "config": self.llm.gen_config,
            "system": system, "prompt": prompt, "attempt": attempt,
        }

    def _get_or_call(self, request: dict, preview: str, call) -> dict:
        """캐시에 있으면 꺼내고, 없으면 call()로 API를 불러 저장한다."""
        key = request_key(request)
        start = time.perf_counter()
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            output, usage, extra = call()
            record = _make_record(key, request, preview, output, usage)
            record |= extra
            if _is_complete(record):  # 빈 답·잘린 답은 저장하지 않음
                self._save(record)
        usage = Usage(**record["usage"])
        self.costs.add(
            request["kind"], request["model"], usage,
            cached=cached, seconds=time.perf_counter() - start,
        )
        return record

    def _save(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[record["key"]] = record



def pack(vector: list[float]) -> str:
    """벡터 → float16 바이트의 base64 글(3,072차원이면 약 8KB)."""
    raw = np.asarray(vector, dtype=np.float16).tobytes()
    return base64.b64encode(raw).decode("ascii")


def unpack(text: str) -> list[float]:
    raw = base64.b64decode(text)
    return np.frombuffer(raw, dtype=np.float16).astype(float).tolist()


def _load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = {}
    with _open(path, "r") as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                records[record["key"]] = record
    return records


def _open(path: Path, mode: str):
    """글 파일로 연다. .gz면 압축을 풀며 읽고 덧붙일 때 압축한다."""
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def _make_record(key, request, preview, output, usage: Usage) -> dict:
    return {
        "key": key,
        "kind": request["kind"],
        "model": request["model"],
        "input": preview[:PREVIEW_CHARS],
        "output": output,
        "usage": _usage_row(usage),
        "created_at": _now(),
    }


def _usage_row(usage: Usage) -> dict:
    row = {"input_tokens": usage.input_tokens,
           "output_tokens": usage.output_tokens}
    if usage.cached_tokens:  # 15장: 캐시된 입력이 찍혔을 때만
        row["cached_tokens"] = usage.cached_tokens
    return row


def _is_complete(record: dict) -> bool:
    """생성은 글이 있고 STOP으로 끝났을 때만 캐시할 만하다."""
    if record["kind"] != "generate":
        return True
    return bool(record["output"].strip()) and (
        record["finish_reason"] == "STOP"
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
