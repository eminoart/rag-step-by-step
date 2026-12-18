"""네트워크 없이 도는 가짜 공급자."""

import pytest

from ragkit.llm import Embeddings, Generation, Usage, add_task_prefix


class FakeLLM:
    """LLM 인터페이스를 흉내 낸다. 부른 횟수를 센다."""

    model = "gemini-3.5-flash-lite"  # 가격표에 있는 이름
    embed_model = "gemini-embedding-2"

    def __init__(self, gen_config=None, embed_dim=3):
        self.gen_config = gen_config or {}
        self.embed_dim = embed_dim
        self.generate_calls = 0
        self.embed_calls = 0
        self.reply = None  # 정해 두면 그 글을 답으로 돌려준다
        self.finish_reason = "STOP"

    def generate(self, prompt, *, system=None):
        self.generate_calls += 1
        text = self.reply if self.reply is not None else (
            f"답{self.generate_calls}: {prompt}"
        )
        return Generation(text, self.model, Usage(10, 20),
                          self.finish_reason, "fake-001")

    def embed_text(self, text, task):
        return add_task_prefix(text, task)

    def embed(self, texts, *, task="document"):
        self.embed_calls += 1
        vectors = [[float(len(t)), 1.0, 0.0] for t in texts]
        return Embeddings(vectors, self.embed_model, Usage(5 * len(texts)))


@pytest.fixture
def fake_llm():
    return FakeLLM()
