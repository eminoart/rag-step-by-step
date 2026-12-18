"""ChatGoogleGenerativeAI와 응답 캐시(LangChain BaseCache를 JSONL로).

LangChain 채팅 모델은 cache=에 BaseCache를 받으면 부르기 전에
lookup(프롬프트, 모델 설정 글)을 보고, 없을 때만 API를 부른 뒤
update로 알려 준다. 여기에 ragkit 캐시와 같은 줄 형식으로 남긴다.
  키   메시지 전체(직렬화) + 모델 설정 글(llm_string) + 몇 번째 시도
  저장 STOP으로 끝난 글만(ragkit cache와 같은 규칙)
키가 없으면 '재생만' 모드: 캐시에 없는 요청은 부르기 전에 멈춘다.
"""

import json
import time
from contextvars import ContextVar
from pathlib import Path

from langchain_core.caches import BaseCache
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from ragkit.cache import _load, _make_record, _open, request_key
from ragkit.config import (
    ANSWER_MODEL, KEY_HELP, MissingApiKeyError, has_api_key, read_api_key,
)
from ragkit.cost import CostLog
from ragkit.llm import Usage

# 같은 프롬프트를 다시 받을 때(형식 검사 재시도) 몇 번째인지. 키에만 쓴다
ATTEMPT: ContextVar[int] = ContextVar("attempt", default=0)
REPLAY_ONLY_KEY = "replay-only"  # 키 없이 재생할 때 넣는 자리표시


class JsonlChatCache(BaseCache):
    def __init__(self, path: Path, costs: CostLog,
                 model: str = ANSWER_MODEL):
        self.path = path
        self.costs = costs
        self.model = model
        self.records = _load(path)
        self.replay_only = not has_api_key()
        self._started = 0.0

    def key(self, prompt: str, llm_string: str) -> str:
        return request_key({"kind": "generate-langchain",
                            "llm": llm_string, "prompt": prompt,
                            "attempt": ATTEMPT.get()})

    def lookup(self, prompt: str, llm_string: str):
        record = self.records.get(self.key(prompt, llm_string))
        if record is None:
            if self.replay_only:  # 부르기 전에 멈춘다(자리표시 키)
                raise MissingApiKeyError(KEY_HELP)
            self._started = time.perf_counter()
            return None
        self.costs.add("generate", self.model, Usage(**record["usage"]),
                       cached=True, seconds=0.0)
        message = AIMessage(content=record["output"], response_metadata={
            "finish_reason": record["finish_reason"]})
        return [ChatGeneration(message=message)]

    def update(self, prompt: str, llm_string: str, return_val) -> None:
        message = return_val[0].message
        meta = message.usage_metadata or {}
        usage = Usage(meta.get("input_tokens"), meta.get("output_tokens"))
        seconds = time.perf_counter() - self._started
        self.costs.add("generate", self.model, usage, cached=False,
                       seconds=seconds)
        reason = message.response_metadata.get("finish_reason")
        text = message.text
        if reason != "STOP" or not text.strip():
            return  # 빈 답·잘린 답은 남기지 않음
        key = self.key(prompt, llm_string)
        record = _make_record(key, {"kind": "generate",
                                    "model": self.model},
                              prompt_preview(prompt), text, usage)
        record["finish_reason"] = reason
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[key] = record

    def clear(self, **kwargs) -> None:
        self.records = {}


def prompt_preview(prompt: str) -> str:
    """미리 보기: 마지막 메시지(질문 쪽) 글의 끝부분."""
    try:
        last = json.loads(prompt)[-1]["kwargs"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return prompt[-60:]
    return str(last)[-60:]


def chat_model(cache: JsonlChatCache, temperature: str = "기본"):
    """답 모델. temperature가 "기본"이면 LangChain 기본값에 맡긴다."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    key = REPLAY_ONLY_KEY if cache.replay_only else read_api_key()
    options = {} if temperature == "기본" else {"temperature": None}
    return ChatGoogleGenerativeAI(model=cache.model, google_api_key=key,
                                  cache=cache, **options)
