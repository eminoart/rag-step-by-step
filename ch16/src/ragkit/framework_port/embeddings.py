"""GoogleGenerativeAIEmbeddings를 감싸 글마다 벡터를 JSONL에 남긴다.

LangChain 임베딩에는 캐시가 없고, 객체를 만들 때 키를 요구한다.
그래서 캐시에 없는 글이 있을 때만 진짜 임베딩 객체를 만든다(키 없이
재생하면 만들지 않음).

숨은 기본값 두 개가 여기서 드러난다.
  task_type  embed_documents는 RETRIEVAL_DOCUMENT, embed_query는
             RETRIEVAL_QUERY를 늘 보낸다(None을 줘도 기본으로 돌아감)
  사용량     LangChain은 응답의 토큰 수를 돌려주지 않는다. 비용은
             글자 수 × TOKENS_PER_CHAR로 추정한다
"""

import json
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings

from ragkit.cache import (
    _load, _make_record, _open, pack, request_key, unpack,
)
from ragkit.config import EMBED_MODEL, read_api_key
from ragkit.cost import CostLog
from ragkit.llm import Usage, add_task_prefix

# 7장 임베딩 캐시(ch07-embed)에서 잰 토큰 수 ÷ 글자 수(fintech 청크
# 62묶음: 35,995토큰 ÷ 49,975자). 사용량을 못 받아 쓰는 추정값
TOKENS_PER_CHAR = 0.72
TASK_TYPE = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY"}


class CachedEmbeddings(Embeddings):
    """LangChain Embeddings 모양 그대로. prefix면 우리 접두어를 붙인다."""

    def __init__(self, path: Path, costs: CostLog, prefix: bool = False,
                 model: str = EMBED_MODEL):
        self.path = path
        self.costs = costs
        self.prefix = prefix
        self.model = model
        self.vectors = {k: unpack(r["output"])
                        for k, r in _load(path).items()}
        self._inner = None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]

    def _embed(self, texts: list[str], task: str) -> list[list[float]]:
        sent = [self.text_to_send(t, task) for t in texts]
        keys = [self.key(t, task) for t in sent]
        missing = {k: t for k, t in zip(keys, sent)
                   if k not in self.vectors}
        for key, text in zip(keys, sent):
            if key not in missing:
                self.costs.add("embed", self.model, estimated(text),
                               cached=True, seconds=0.0)
        if missing:
            self._call(list(missing.values()), task)
        return [self.vectors[k] for k in keys]

    def text_to_send(self, text: str, task: str) -> str:
        return add_task_prefix(text, task) if self.prefix else text

    def key(self, text: str, task: str) -> str:
        return request_key({"kind": "embed-langchain", "model": self.model,
                            "task_type": TASK_TYPE[task], "text": text})

    def _call(self, texts: list[str], task: str) -> None:
        start = time.perf_counter()
        if task == "query":
            vectors = [self.inner().embed_query(texts[0])]
        else:
            vectors = self.inner().embed_documents(texts)
        seconds = (time.perf_counter() - start) / len(texts)
        self._save(texts, task, vectors)
        for text in texts:
            self.costs.add("embed", self.model, estimated(text),
                           cached=False, seconds=seconds)

    def inner(self):
        """진짜 LangChain 임베딩(처음 필요할 때 키를 읽어 만든다)."""
        if self._inner is None:
            from langchain_google_genai import (
                GoogleGenerativeAIEmbeddings,
            )
            self._inner = GoogleGenerativeAIEmbeddings(
                model=self.model, google_api_key=read_api_key())
        return self._inner

    def _save(self, texts: list[str], task: str,
              vectors: list[list[float]]) -> None:
        """한 번 부른 묶음을 한 번에 덧붙인다(gz 조각이 덜 생기게)."""
        lines = []
        for text, vector in zip(texts, vectors):
            key = self.key(text, task)
            packed = pack(vector)  # 재생과 같은 값이 되게 줄여서 쓴다
            record = _make_record(key, {"kind": "embed",
                                        "model": self.model},
                                  text, packed, estimated(text))
            record["task_type"] = TASK_TYPE[task]
            lines.append(json.dumps(record, ensure_ascii=False) + "\n")
            self.vectors[key] = unpack(packed)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _open(self.path, "a") as f:
            f.writelines(lines)


def estimated(text: str) -> Usage:
    """추정 토큰 수(LangChain이 사용량을 돌려주지 않아서)."""
    return Usage(input_tokens=round(len(text) * TOKENS_PER_CHAR))
