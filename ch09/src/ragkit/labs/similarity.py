"""문장 세 개를 임베딩해 코사인 유사도 표를 본다(1장).

uv run python -m ragkit.labs.similarity
코사인을 왜 이렇게 계산하는지는 3장에서 직접 짠다.
"""

import numpy as np

from ragkit.labs.common import cached_gemini, friendly_errors, print_cost

SENTENCES = [
    "연차는 반차 단위로 나눠 쓸 수 있습니다.",
    "휴가를 반나절씩 쪼개서 써도 되나요?",
    "출장비는 영수증을 첨부해 정산합니다.",
]


def cosine_table(vectors: list[list[float]]) -> np.ndarray:
    """모든 쌍의 코사인 유사도(1에 가까울수록 뜻이 가깝다)."""
    m = np.array(vectors)
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    return m @ m.T


def print_table(sentences: list[str], table: np.ndarray) -> None:
    for n, sentence in enumerate(sentences, 1):
        print(f"  [{n}] {sentence}")
    header = "".join(f"{f'[{n}]':>8}" for n in range(1, len(table) + 1))
    print(f"      {header}")
    for n, row in enumerate(table, 1):
        cells = "".join(f"{value:8.3f}" for value in row)
        print(f"  [{n}] {cells}")


def main() -> None:
    llm = cached_gemini("ch01-similarity")
    with friendly_errors():
        result = llm.embed(SENTENCES)  # 질의·문서 구분은 3장
    print(f"[임베딩] 벡터 {len(result.vectors)}개, "
          f"길이 {len(result.vectors[0])}")
    print_table(SENTENCES, cosine_table(result.vectors))
    print_cost(llm)


if __name__ == "__main__":
    main()
