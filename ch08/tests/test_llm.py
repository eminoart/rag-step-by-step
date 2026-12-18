"""GeminiLLM을 가짜 클라이언트로 확인한다(네트워크 없음)."""

from types import SimpleNamespace

import pytest
from google.genai import types

from ragkit import config
from ragkit.config import MissingApiKeyError, read_api_key
from ragkit.llm import GeminiLLM, add_task_prefix


class FakeModels:
    def __init__(self):
        self.last = {}

    def generate_content(self, *, model, contents, config):
        self.last = {"model": model, "contents": contents,
                     "config": config}
        meta = SimpleNamespace(prompt_token_count=7,
                               candidates_token_count=5,
                               thoughts_token_count=3)
        candidate = SimpleNamespace(finish_reason=types.FinishReason.STOP)
        return SimpleNamespace(text="답", usage_metadata=meta,
                               candidates=[candidate],
                               model_version="gemini-test-001")

    def embed_content(self, *, model, contents, config):
        self.last = {"model": model, "contents": contents,
                     "config": config}
        embeddings = [SimpleNamespace(values=(0.1, 0.2)) for _ in contents]
        return SimpleNamespace(embeddings=embeddings, usage_metadata=None)

    def count_tokens(self, *, model, contents):
        self.last = {"model": model, "contents": contents}
        return SimpleNamespace(total_tokens=len(contents))


@pytest.fixture
def gemini():
    models = FakeModels()
    return GeminiLLM(client=SimpleNamespace(models=models)), models


def test_generate_counts_thinking_as_output(gemini):
    llm, models = gemini
    result = llm.generate("질문", system="규정 도우미")
    assert result.text == "답"
    assert result.usage.input_tokens == 7
    assert result.usage.output_tokens == 5 + 3
    assert models.last["config"].system_instruction == "규정 도우미"


def test_generate_keeps_finish_reason_and_version(gemini):
    llm, _ = gemini
    result = llm.generate("질문")
    assert result.finish_reason == "STOP"
    assert result.model_version == "gemini-test-001"


def test_generate_sends_fixed_config():
    models = FakeModels()
    llm = GeminiLLM(client=SimpleNamespace(models=models),
                    gen_config={"max_output_tokens": 50})
    llm.generate("질문", system="짧게")
    assert models.last["config"].max_output_tokens == 50
    assert models.last["config"].system_instruction == "짧게"


def test_embed_sends_dimension(gemini):
    llm, models = gemini
    llm.embed(["가"])
    assert models.last["config"].output_dimensionality == 3072


def test_generate_does_not_send_temperature(gemini):
    llm, models = gemini
    llm.generate("질문")
    assert models.last["config"].temperature is None


def test_embed_one_content_per_text(gemini):
    llm, models = gemini
    result = llm.embed(["가", "나", "다"], task="query")
    assert len(models.last["contents"]) == 3
    assert len(result.vectors) == 3
    first = models.last["contents"][0].parts[0].text
    assert first == "task: search result | query: 가"
    assert result.usage.input_tokens is None  # 응답에 없으면 모름


def test_count_tokens_uses_answer_model(gemini):
    llm, models = gemini
    assert llm.count_tokens("연차") == 2
    assert models.last["model"] == llm.model


def test_task_prefix():
    assert add_task_prefix("휴가", "document") == (
        "title: none | text: 휴가"
    )


@pytest.fixture
def no_env_keys(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)  # 저장소의 .env를 읽지 않게


def test_missing_key_is_friendly(no_env_keys):
    with pytest.raises(MissingApiKeyError, match=".env.example"):
        read_api_key()
    assert config.has_api_key() is False


def test_key_from_env(no_env_keys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-value")
    assert read_api_key() == "test-value"


def test_both_keys_warn(no_env_keys, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "a")
    monkeypatch.setenv("GOOGLE_API_KEY", "b")
    with pytest.warns(UserWarning, match="하나만"):
        assert read_api_key() == "b"


def test_key_is_read_only_when_calling(no_env_keys):
    llm = GeminiLLM()  # 키가 없어도 만들 수는 있다
    with pytest.raises(MissingApiKeyError):
        llm.generate("질문")
