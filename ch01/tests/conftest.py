"""네트워크 없이 도는 가짜 공급자."""

import pytest

from ragkit.llm import Embeddings, Generation, Usage


class FakeLLM:
    """LLM 인터페이스를 흉내 낸다. 부른 횟수를 센다."""

    model = "gemini-3.5-flash-lite"  # 가격표에 있는 이름
    embed_model = "gemini-embedding-2"

    def __init__(self):
        self.generate_calls = 0
        self.embed_calls = 0

    def generate(self, prompt, *, system=None):
        self.generate_calls += 1
        text = f"답{self.generate_calls}: {prompt}"
        return Generation(text, self.model, Usage(10, 20))

    def embed(self, texts, *, task="document"):
        self.embed_calls += 1
        vectors = [[float(len(t)), 1.0, 0.0] for t in texts]
        return Embeddings(vectors, self.embed_model, Usage(5 * len(texts)))


@pytest.fixture
def fake_llm():
    return FakeLLM()
