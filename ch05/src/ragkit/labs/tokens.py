"""같은 뜻의 한국어·영어 문장 토큰 수를 센다(1장).

uv run python -m ragkit.labs.tokens
count_tokens는 무료이고 답을 만들지 않는다. 캐시하지 않는다.
"""

from pathlib import Path

from ragkit.labs.common import friendly_errors, read_doc
from ragkit.llm import GeminiLLM

PAIRS = [
    ("연차는 반차 단위로 나눠 쓸 수 있습니다.",
     "Annual leave can be taken in half-day units."),
    ("출장비는 영수증을 첨부해 다음 달 5일까지 정산합니다.",
     "Travel expenses are settled with receipts by the 5th "
     "of the next month."),
    ("노트북을 잃어버리면 즉시 보안팀에 신고해야 합니다.",
     "If you lose your laptop, report it to the security team "
     "immediately."),
]
POLICY_DOC = Path("data/policy/leave.md")


def count_pairs(llm: GeminiLLM) -> list[tuple[str, int, str, int]]:
    """(한국어, 토큰 수, 영어, 토큰 수) 목록."""
    return [
        (ko, llm.count_tokens(ko), en, llm.count_tokens(en))
        for ko, en in PAIRS
    ]


def print_table(rows: list[tuple[str, int, str, int]]) -> None:
    print("[같은 뜻, 다른 언어]")
    for n, (ko, ko_tokens, en, en_tokens) in enumerate(rows, 1):
        print(f"  [{n}] 한국어 {len(ko)}자 {ko_tokens}토큰 | "
              f"영어 {len(en)}자 {en_tokens}토큰 | "
              f"토큰 비(한/영) {ko_tokens / en_tokens:.2f}")


def main() -> None:
    doc = read_doc(POLICY_DOC)  # 파일부터: 없으면 API 전에 멈춤
    llm = GeminiLLM()
    with friendly_errors():
        rows = count_pairs(llm)
        doc_tokens = llm.count_tokens(doc)
    print_table(rows)
    print(f"[규정 한 쪽] {POLICY_DOC}: {len(doc)}자, {doc_tokens}토큰")


if __name__ == "__main__":
    main()
