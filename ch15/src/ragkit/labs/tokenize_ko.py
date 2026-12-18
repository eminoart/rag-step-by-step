"""한국어를 어떻게 자르나: 공백 분리·형태소·품사 고르기·사용자 사전.

uv run python -m ragkit.labs.tokenize_ko

① 문장 몇 개를 네 방식으로 잘라 나란히 본다.
② 실패 장면: 띄어쓰기만 다른 두 질문을 7장 ⑤ 청크 124개에 BM25로
   찾아, 공백 분리는 둘을 다른 말로 보고 형태소는 같은 말로 보는지.
API는 부르지 않는다(청크는 7장 캐시에서 다시 만든다).
"""

from ragkit.labs.fintech import costs
from ragkit.labs.keyword import USER_DICT, bm25_index, prepare
from ragkit.search.bm25 import tokenize

SENTENCES = (
    "대출이자를 미리 갚으면 수수료가 있나요?",
    "특약 제6조에 따라 기본약관 제11조 ②의 이율을 준다.",
    "여울 정기예금 플러스의 12개월 금리는 연 3.25%다.",
)
PAIRS = (("대출이자", "대출 이자"),
         ("중도상환수수료", "중도상환 수수료"))
WAYS = (("공백 분리", "space", None), ("형태소", "morph", None),
        ("품사 고르기", "pos", None), ("+ 사용자 사전", "pos", USER_DICT))


def main() -> None:
    print("[① 자르기]")
    for text in SENTENCES:
        print(f"  {text}")
        for label, how, user_dict in WAYS:
            print(f"    {label:<8} {tokenize(text, how, user_dict)}")
    setup = prepare(costs())
    chunks = setup.dense.chunks
    print(f"[② 띄어쓰기만 다른 질문] 7장 ⑤ 청크 {len(chunks)}개, BM25")
    for how in ("space", "pos"):
        index = bm25_index(chunks, how)
        for pair in PAIRS:
            for query in pair:
                show(index, chunks, query, how)


def show(index, chunks, query: str, how: str) -> None:
    tokens = tokenize(query, how)
    found = index.search(tokens, len(chunks))
    top = ", ".join(chunks[n].doc_id for n, _ in found[:3]) or "없음"
    name = "공백 분리" if how == "space" else "품사 고르기"
    print(f"  {name} '{query}' → {tokens}: 걸린 청크 {len(found)}개, "
          f"상위 3 {top}")


if __name__ == "__main__":
    main()
