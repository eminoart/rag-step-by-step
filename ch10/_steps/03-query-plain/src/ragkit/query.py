"""질문 고쳐 묻기(10장, 단계 3 시점): 캐시·시간 재기 없이 핵심만.

rewrite는 고친 질문 1개, multi는 검색 질문 3개(JSON), hyde는 가짜 답
한 단락을 돌려준다. 모두 검색에 쓸 글의 목록이다.
"""

import json

N_MULTI = 3  # 멀티쿼리 수

REWRITE = ("너는 은행 문서 검색을 돕는다. 사용자 질문을 문서에서 찾기 "
           "좋은 질문 한 문장으로 고쳐 쓴다. 질문에 없는 상품 이름이나 "
           "숫자는 더하지 않는다. 고친 질문만 쓴다.")
MULTI = ("너는 은행 문서 검색을 돕는다. 사용자 질문과 뜻이 같은 검색 "
         f"질문 {N_MULTI}개를 서로 다른 말로 쓴다. 질문에 없는 상품 "
         "이름이나 숫자는 더하지 않는다.")
HYDE = ("너는 은행 상품 문서를 쓰는 사람이다. 질문에 답하는 문서의 한 "
        "단락을 세 문장 안팎으로 쓴다. 정확한 내용을 몰라도 실제 문서처럼 "
        "쓴다. 단락만 쓴다.")


def rewrite(llm, question: str) -> list[str]:
    reply = llm.generate(f"질문: {question}", system=REWRITE)
    return [reply.text.strip()]


def multi(llm, question: str) -> list[str]:
    """llm은 JSON으로 답하게 설정한 것({"queries": [...]})."""
    prompt = f"질문: {question}\n\n검색 질문 {N_MULTI}개를 만드세요."
    reply = llm.generate(prompt, system=MULTI)
    return json.loads(reply.text)["queries"][:N_MULTI]


def hyde(llm, question: str) -> list[str]:
    reply = llm.generate(f"질문: {question}", system=HYDE)
    return [reply.text.strip()]
