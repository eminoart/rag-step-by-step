"""LLM 공급자 인터페이스와 Gemini 구현.

책 전체가 이 두 메서드만 부른다: generate()와 embed().
공급자를 바꿀 때(13장)는 이 파일에 클래스 하나를 더한다(OllamaLLM).
"""

import json
import urllib.request
from dataclasses import dataclass
from typing import Literal, Protocol

from google import genai
from google.genai import types

from ragkit.config import (
    ANSWER_MODEL, EMBED_DIM, EMBED_MODEL, read_api_key,
)

EmbedTask = Literal["query", "document"]


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None = None
    output_tokens: int | None = None  # 생각 토큰 포함
    # 15장: 입력 중 서버 암묵 캐시에서 온 토큰(보고만, 비용은 정가)
    cached_tokens: int | None = None


@dataclass(frozen=True)
class Generation:
    text: str
    model: str
    usage: Usage
    finish_reason: str | None = None  # 정상으로 끝나면 "STOP"
    model_version: str | None = None  # 응답이 알려 준 실제 모델


@dataclass(frozen=True)
class Embeddings:
    vectors: list[list[float]]
    model: str
    usage: Usage


class LLM(Protocol):
    """공급자가 지켜야 할 모양. 아래 속성은 캐시 키에 쓴다."""

    provider: str  # 13장: 답 형식 설정을 공급자마다 고른다
    model: str
    embed_model: str
    gen_config: dict  # 생성 때 늘 보내는 설정
    embed_dim: int

    def generate(
        self, prompt: str, *, system: str | None = None
    ) -> Generation: ...

    def embed(
        self, texts: list[str], *, task: EmbedTask = "document"
    ) -> Embeddings: ...

    def embed_text(self, text: str, task: EmbedTask) -> str: ...


def add_task_prefix(text: str, task: EmbedTask) -> str:
    """gemini-embedding-2는 task_type 대신 글 앞 접두어를 쓴다."""
    if task == "query":
        return f"task: search result | query: {text}"
    return f"title: none | text: {text}"


class GeminiLLM:
    """Gemini 공급자: generate_content와 embed_content."""

    provider = "gemini"

    def __init__(
        self,
        model: str = ANSWER_MODEL,
        embed_model: str = EMBED_MODEL,
        client: genai.Client | None = None,
        *,
        gen_config: dict | None = None,
        embed_dim: int = EMBED_DIM,
    ):
        self.model = model
        self.embed_model = embed_model
        self.gen_config = gen_config or {}
        self.embed_dim = embed_dim
        self._client = client  # 테스트에서 가짜 클라이언트를 넣음

    @property
    def client(self) -> genai.Client:
        # 처음 API를 부를 때 키를 읽는다(캐시만 쓰면 키가 없어도 됨)
        if self._client is None:
            retry = types.HttpRetryOptions(attempts=4)  # 429·5xx 재시도
            self._client = genai.Client(
                api_key=read_api_key(),
                http_options=types.HttpOptions(retry_options=retry),
            )
        return self._client

    def generate(
        self, prompt: str, *, system: str | None = None
    ) -> Generation:
        # temperature는 보내지 않는다: Gemini 4·3.6+는 무시하고,
        # 그 전 Gemini 3은 기본값 권장. 재현성은 캐시로 지킨다
        config = types.GenerateContentConfig(
            system_instruction=system, **self.gen_config
        )
        response = self.client.models.generate_content(
            model=self.model, contents=prompt, config=config
        )
        meta = response.usage_metadata
        usage = Usage(
            input_tokens=meta.prompt_token_count if meta else None,
            output_tokens=_output_tokens(meta),
            cached_tokens=getattr(
                meta, "cached_content_token_count", None
            ),
        )
        return Generation(
            response.text or "", self.model, usage,
            finish_reason=_finish_reason(response),
            model_version=response.model_version,
        )

    def embed_text(self, text: str, task: EmbedTask) -> str:
        """API에 실제로 보내는 글(접두어 포함)."""
        return add_task_prefix(text, task)

    def embed(
        self, texts: list[str], *, task: EmbedTask = "document"
    ) -> Embeddings:
        # 문자열 목록을 그대로 넘기면 SDK가 Content 하나로 묶는다.
        # 글마다 벡터 하나를 받으려고 Content를 따로 만든다.
        contents = [
            types.Content(parts=[types.Part(text=self.embed_text(t, task))])
            for t in texts
        ]
        config = types.EmbedContentConfig(
            output_dimensionality=self.embed_dim
        )
        response = self.client.models.embed_content(
            model=self.embed_model, contents=contents, config=config
        )
        vectors = [list(e.values) for e in response.embeddings]
        meta = response.usage_metadata
        usage = Usage(input_tokens=meta.prompt_token_count if meta else None)
        return Embeddings(vectors, self.embed_model, usage)

    def count_tokens(self, text: str) -> int:
        """토큰 수만 센다(인터페이스 밖, Gemini 전용)."""
        response = self.client.models.count_tokens(
            model=self.model, contents=text
        )
        return response.total_tokens


OLLAMA_URL = "http://127.0.0.1:11434"  # 내 컴퓨터에서 도는 Ollama


class OllamaError(RuntimeError):
    """Ollama가 안 떠 있거나 모델이 없을 때."""


class OllamaLLM:
    """로컬 Ollama 공급자(13장): /api/chat 하나만 부른다(생성 전용).

    키가 없고 문서가 밖으로 나가지 않는다. 표준 라이브러리로 HTTP를
    보내므로 새 의존성도 없다. gen_config는 요청 본문에 그대로 넣는다
    (format에 JSON 스키마, think, options.num_ctx 등).
    """

    provider = "ollama"
    embed_model = ""  # 임베딩은 Gemini 그대로(생성만 바꿈)
    embed_dim = 0

    def __init__(self, model: str, *, gen_config: dict | None = None,
                 url: str = OLLAMA_URL, timeout: float = 600.0):
        self.model = model
        self.gen_config = gen_config or {}
        self.url = url
        self.timeout = timeout

    def generate(
        self, prompt: str, *, system: str | None = None
    ) -> Generation:
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        body = {"model": self.model, "messages": messages,
                "stream": False, **self.gen_config}
        reply = self._post("/api/chat", body)
        usage = Usage(reply.get("prompt_eval_count"),
                      reply.get("eval_count"))
        done = reply.get("done_reason")
        return Generation(
            reply["message"]["content"], self.model, usage,
            finish_reason="STOP" if done == "stop" else done,
            model_version=reply.get("model"),
        )

    def digests(self) -> list[str]:
        """내려받아 둔 모델의 다이제스트(ollama list의 ID)."""
        return [m["digest"] for m in self._call("/api/tags")["models"]]

    def _post(self, path: str, body: dict) -> dict:
        return self._call(path, json.dumps(body).encode("utf-8"))

    def _call(self, path: str, data: bytes | None = None) -> dict:
        request = urllib.request.Request(
            self.url + path, data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request,
                                        timeout=self.timeout) as r:
                return json.load(r)
        except OSError as e:  # 연결 거부·모델 없음(404) 등
            raise OllamaError(
                f"Ollama({self.url})를 부르지 못했습니다: {e}\n"
                f"  ollama serve로 띄우고 ollama pull {self.model}"
            ) from None

    def embed_text(self, text: str, task: EmbedTask) -> str:
        return text

    def embed(self, texts, *, task="document"):
        raise NotImplementedError("OllamaLLM은 생성에만 쓴다")


def _output_tokens(meta) -> int | None:
    """출력 토큰 = 답 토큰 + 생각 토큰(둘 다 출력 단가)."""
    if meta is None or meta.candidates_token_count is None:
        return None
    return meta.candidates_token_count + (meta.thoughts_token_count or 0)


def _finish_reason(response) -> str | None:
    """첫 후보가 끝난 이유. SDK 열거형을 "STOP" 같은 글자로 바꾼다."""
    if not response.candidates:
        return None
    reason = response.candidates[0].finish_reason
    return None if reason is None else str(reason.value)
