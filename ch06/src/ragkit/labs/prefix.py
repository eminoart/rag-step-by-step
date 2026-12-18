"""질의·문서 접두어를 바꿔 검색 순위가 어떻게 흔들리는지 본다(3장).

uv run python -m ragkit.labs.prefix

gemini-embedding-2는 task_type 대신 글 앞 접두어로 용도를 나눈다.
  질의: "task: search result | query: …"
  문서: "title: none | text: …"
기준(2장 그대로)은 cache/ch02-rag.jsonl, 바꾼 것은
cache/ch03-prefix.jsonl에서 재생된다(책과 같으면 키 불필요).
"""

from ragkit.cost import CostLog
from ragkit.config import LOG_DIR
from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME
from ragkit.labs.yardstick import (
    doc_matrix, load_chunks, print_row, query_matrix, rank,
)
from ragkit.llm import EmbedTask, GeminiLLM

EXPERIMENT_CACHE = "ch03-prefix"


class PlainGemini(GeminiLLM):
    """접두어를 붙이지 않는 Gemini(실험용)."""

    def embed_text(self, text: str, task: EmbedTask) -> str:
        return text


def main() -> None:
    costs = CostLog(LOG_DIR / "costs.jsonl")
    llm = cached_gemini(CACHE_NAME, costs=costs)
    plain = cached_gemini(EXPERIMENT_CACHE, PlainGemini(), costs)
    other = cached_gemini(EXPERIMENT_CACHE, costs=costs)
    chunks = load_chunks()
    questions = load_questions()
    with friendly_errors():
        docs = doc_matrix(llm, chunks)
        queries = query_matrix(llm, questions)
        docs_plain = doc_matrix(plain, chunks)
        queries_plain = query_matrix(plain, questions)
        queries_as_doc = query_matrix(other, questions, task="document")

    base = rank(queries, docs)
    print("[상위 5개] 기준 = 질의에 질의 접두어, 문서에 문서 접두어(2장)")
    print_row("기준", questions, base, base, chunks)
    print_row("질의에 문서 접두어", questions,
              rank(queries_as_doc, docs), base, chunks)
    print_row("질의 접두어 없음", questions,
              rank(queries_plain, docs), base, chunks)
    print_row("양쪽 다 접두어 없음", questions,
              rank(queries_plain, docs_plain), base, chunks)
    print_cost(llm)


if __name__ == "__main__":
    main()
