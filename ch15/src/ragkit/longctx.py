"""긴 문맥 방식(15장): 검색 없이 법령 전문을 한 번에 넣고 답한다.

조문 223개를 법 → 영 → 규칙, 조 번호 순으로 [1]~[223] 번호를 붙여
이어 붙인다. 청크(235개)가 아니라 조문 하나가 한 덩어리다. 그다음
지시, 맨 끝에 질문이 온다. 프롬프트 모양은 5장 ③ 구조화 출력 그대로라
답·인용·거절·형식 검사를 기본 RAG와 같은 코드로 다룬다. 다른 점은
넣는 청크가 '검색 상위 5개'가 아니라 '전부'라는 것 하나다.
"""

from ragkit.cache import CachedLLM
from ragkit.generate import Answer, answer_with_citations
from ragkit.graph import article_key
from ragkit.law import split_articles
from ragkit.pipeline import Hit

NO_SPLIT = 10**9  # 조문을 항 단위로 나누지 않는다


def law_articles(docs: list) -> list[Hit]:
    """조문 하나 = 청크 하나, 법 → 영 → 규칙·조 번호 순."""
    chunks = split_articles(docs, size=NO_SPLIT)
    chunks.sort(key=lambda c: article_key(c.doc_id))
    return [Hit(c, 0.0) for c in chunks]  # 점수는 쓰지 않는다


def reorder(hits: list[Hit], order: list[str]) -> list[Hit]:
    """조문 id 차례(order)대로 다시 늘어놓는다(위치 실험)."""
    by_id = {h.chunk.doc_id: h for h in hits}
    return [by_id[a] for a in order]


def answer_long(llm: CachedLLM, question: str, hits: list[Hit],
                titles: dict[str, str]) -> Answer:
    """법령 전문 → 지시 → 질문 한 번 부르기(형식이 깨지면 1회 다시)."""
    return answer_with_citations(llm, "json", question, hits, titles)
