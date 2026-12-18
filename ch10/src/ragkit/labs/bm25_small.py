"""BM25를 손으로 따라가기: 짧은 청크 세 개와 질문 하나(키 불필요).

uv run python -m ragkit.labs.bm25_small

역색인(단어 → 청크마다 나온 횟수)을 보이고, 질문 단어마다
IDF와 청크별 점수를 나눠 찍는다. 띄어쓰기로 자른다(토큰화는 다음 단계).
"""

from ragkit.search.bm25 import BM25, idf, space_tokens

CHUNKS = (
    "중도해지 이율 경과 기간별 이율 표",
    "만기 후 이율 기본금리 50%",
    "중도해지 신청 앱 중도해지 수수료 없음 중도해지 확인",
)
QUESTION = "중도해지 이율"


def main() -> None:
    docs = [space_tokens(c) for c in CHUNKS]
    bm25 = BM25(docs)
    print("[청크]")
    for n, (text, tokens) in enumerate(zip(CHUNKS, docs)):
        print(f"  {n} {text} ({len(tokens)}단어)")
    print(f"  평균 길이 {bm25.avg_length:.2f}단어, k1 {bm25.k1}, "
          f"b {bm25.b}")
    print("[역색인] 단어 → {청크 번호: 나온 횟수}")
    for term, postings in bm25.index.items():
        print(f"  {term}: {postings}")
    query = space_tokens(QUESTION)
    print(f"[질문] {QUESTION} → {query}")
    for term in query:
        n_with = len(bm25.index.get(term, {}))
        parts = ", ".join(f"{s:.3f}" for s in bm25.term_score(term))
        print(f"  {term}: 든 청크 {n_with}/{len(docs)}, "
              f"IDF {idf(len(docs), n_with):.3f}, 청크별 [{parts}]")
    total = ", ".join(f"{s:.3f}" for s in bm25.scores(query))
    print(f"[합] 청크별 [{total}]")
    order = " > ".join(f"{n}({s:.3f})" for n, s in bm25.search(query, 3))
    print(f"[순위] {order}")


if __name__ == "__main__":
    main()
