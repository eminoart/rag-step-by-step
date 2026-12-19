"""하드 네거티브(부록 ①): 헷갈리기 쉬운 '틀린 청크' 하나.

2부 기본 검색(벡터 검색)으로 학습 질문을 찾아 상위 10개를 본다.
정답 문서의 청크는 빼고, 형제 상품(종류는 같고 이름이 다른 상품,
예: 체크카드 대 체크카드 플러스)의 청크가 있으면 그것을 먼저 고른다.
없으면 상품이 다른 청크, 같은 상품의 다른 문서(약관 대 설명서)는
맨 뒤에 쓴다. 형제 상품도 같은 문장을 나눠 써 답이 들어 있을 수 있다.
"""

from ragkit.labs.keyword import product_in

TOP = 10  # 하드 네거티브를 찾는 검색 상위 수
# 상품 종류(이름 끝말). 종류가 같고 이름이 다르면 형제 상품
KINDS = ("예금", "적금", "대출", "카드", "통장", "송금", "지갑")


def kind_of(product: str | None) -> str | None:
    if product is None:
        return None
    for kind in KINDS:
        if kind in product:
            return kind
    return None


def is_sibling(a: str | None, b: str | None) -> bool:
    """종류는 같고 이름이 다른 상품인가."""
    return (a is not None and b is not None and a != b
            and kind_of(a) is not None and kind_of(a) == kind_of(b))


def hard_negative(doc_id: str, ranked: list[int], chunks: list,
                  titles: dict[str, str]) -> tuple[int, str] | None:
    """(청크 번호, 고른 까닭). ranked는 검색 순위의 청크 번호."""
    mine = product_in(titles[doc_id])
    others = [n for n in ranked[:TOP] if chunks[n].doc_id != doc_id]
    for n in others:
        if is_sibling(mine, product_in(titles[chunks[n].doc_id])):
            return n, "형제 상품"
    for n in others:
        product = product_in(titles[chunks[n].doc_id])
        if mine is None or product != mine:
            return n, "다른 문서"
    return (others[0], "같은 상품 다른 문서") if others else None


# ---- 결과를 본 뒤 고친 칸(작가 결정 11, 판정 밖 참고)
# 정답 청크와 글자까지 같은 줄이 있는 후보는 답을 담은 또 하나의
# 정답(거짓 음성)일 수 있어 건너뛴다. 기본 동작(hard_negative)은 그대로.
SHARED_MIN = 12  # 이 글자 수를 넘는 줄만 비교한다(짧은 머리글 빼기)


def long_lines(text: str) -> set[str]:
    return {line.strip() for line in text.splitlines()
            if len(line.strip()) > SHARED_MIN}


def shares_line(a: str, b: str) -> bool:
    """두 청크에 글자까지 같은 긴 줄이 하나라도 있나."""
    return bool(long_lines(a) & long_lines(b))


def clean_negative(doc_id: str, ranked: list[int], chunks: list,
                   titles: dict[str, str],
                   positive: str) -> tuple[int, str] | None:
    """hard_negative와 같은 차례로 고르되, 상위 10에서 정답 청크와
    줄을 공유하는 후보는 빼고 다음 후보로 바꾼다."""
    kept = [n for n in ranked[:TOP]
            if not shares_line(positive, chunks[n].text)]
    return hard_negative(doc_id, kept, chunks, titles)
