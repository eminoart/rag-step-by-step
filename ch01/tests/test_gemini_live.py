"""실제 Gemini 호출. 키가 있을 때만 돈다: uv run pytest -m live"""

import pytest

from ragkit.config import has_api_key
from ragkit.llm import GeminiLLM

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not has_api_key(), reason="GEMINI_API_KEY 없음"),
]


def test_generate_returns_text_and_tokens():
    result = GeminiLLM().generate("1+1은? 숫자만 답하세요.")
    assert result.text.strip()
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


def test_embed_returns_one_vector_per_text():
    result = GeminiLLM().embed(["연차", "출장비"])
    assert len(result.vectors) == 2
    assert len(result.vectors[0]) == 3072  # 기본 차원


def test_count_tokens_is_positive():
    assert GeminiLLM().count_tokens("연차는 반차 단위로 쓸 수 있습니다.") > 0
