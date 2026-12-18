"""실패 사례: 여러 글을 그냥 목록으로 넘기면 벡터가 하나로 합쳐진다(3장).

uv run python -m ragkit.labs.batch_trap

embed_content에 문자열 목록을 그대로 넘기면 오류 없이 벡터 1개가 온다
(공식 문서: "one aggregated embedding"). 글마다 Content로 감싸야
글 수만큼 벡터가 온다. ragkit의 GeminiLLM.embed는 감싸서 보낸다.
캐시: 제대로 = cache/ch01-similarity.jsonl, 잘못 = cache/ch03-trap.jsonl
"""

from ragkit.config import LOG_DIR
from ragkit.cost import CostLog
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.similarity import SENTENCES
from ragkit.llm import Embeddings, EmbedTask, GeminiLLM, Usage
from ragkit.pipeline import embed_texts
from ragkit.search import normalize


class ListGemini(GeminiLLM):
    """잘못된 예: 글 목록을 Content로 감싸지 않고 그대로 넘긴다."""

    def embed(
        self, texts: list[str], *, task: EmbedTask = "document"
    ) -> Embeddings:
        contents = [self.embed_text(t, task) for t in texts]  # 문자열 목록
        response = self.client.models.embed_content(
            model=self.embed_model, contents=contents
        )
        vectors = [list(e.values) for e in response.embeddings]
        meta = response.usage_metadata
        usage = Usage(input_tokens=meta.prompt_token_count if meta else None)
        return Embeddings(vectors, self.embed_model, usage)


def main() -> None:
    costs = CostLog(LOG_DIR / "costs.jsonl")
    right = cached_gemini("ch01-similarity", costs=costs)
    wrong = cached_gemini("ch03-trap", ListGemini(), costs)
    with friendly_errors():
        good = right.embed(SENTENCES).vectors
        bad = wrong.embed(SENTENCES).vectors
    print(f"[Content로 감쌈] 글 {len(SENTENCES)}개 → 벡터 {len(good)}개")
    print(f"[목록 그대로]   글 {len(SENTENCES)}개 → 벡터 {len(bad)}개 "
          "(오류 없음)")
    merged = normalize(bad)[0]
    print("[합쳐진 벡터와 각 글의 코사인]")
    for sentence, vector in zip(SENTENCES, normalize(good)):
        print(f"  {float(merged @ vector):.3f}  {sentence}")
    print("[ragkit의 개수 확인] embed_texts에 잘못된 공급자를 넣으면")
    try:
        embed_texts(wrong, SENTENCES, "document")
    except ValueError as e:
        print(f"  ValueError: {e}")
    print_cost(right)


if __name__ == "__main__":
    main()
