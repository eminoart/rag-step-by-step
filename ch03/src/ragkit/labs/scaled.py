"""길이를 일부러 바꾼 벡터로 내적 순위가 깨지는 장면을 본다(3장).

uv run python -m ragkit.labs.scaled

Gemini 벡터는 이미 길이 1이라 '정규화 함/안 함'은 차이가 없다.
그래서 청크 벡터마다 길이를 0.5~1.5배로 바꿔(방향은 그대로) 비교한다.
키 없이 cache/ch02-rag.jsonl에서 재생된다.
"""

import numpy as np

from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME
from ragkit.labs.yardstick import (
    doc_matrix, load_chunks, print_row, query_matrix, rank,
)
from ragkit.search import normalize

SEED = 0  # 같은 길이 배율이 나오게
LOW, HIGH = 0.5, 1.5


def scale_rows(vectors: np.ndarray) -> np.ndarray:
    """행마다 다른 배율을 곱한다. 방향(뜻)은 그대로, 길이만 바뀐다."""
    rng = np.random.default_rng(SEED)
    factors = rng.uniform(LOW, HIGH, size=(len(vectors), 1))
    return vectors * factors.astype(np.float32)


def print_detail(n, questions, scores, lengths, base, broken, chunks):
    """한 문항의 상위 5개를 기준과 나란히(내적 = 코사인 × 길이)."""
    q = questions[n]
    print(f"[{q['id']}] {q['question']} (정답 문서 {', '.join(q['docs'])})")
    print("  기준 순위: 코사인         길이를 바꾼 뒤: 코사인 × 길이 = 내적")
    for rank_no, (a, b) in enumerate(zip(base[n], broken[n]), 1):
        left = f"{chunks[a].doc_id} {scores[n, a]:.3f}"
        right = (f"{chunks[b].doc_id} {scores[n, b]:.3f} × "
                 f"{lengths[b]:.2f} = {scores[n, b] * lengths[b]:.3f}")
        print(f"  {rank_no}. {left:<22}{right}")


def main() -> None:
    llm = cached_gemini(CACHE_NAME)
    chunks = load_chunks()
    questions = load_questions()
    with friendly_errors():
        docs = normalize(doc_matrix(llm, chunks))
        queries = normalize(query_matrix(llm, questions))
    scaled = scale_rows(docs)
    lengths = np.linalg.norm(scaled, axis=1)
    print(f"[길이] 청크 벡터 {len(scaled)}개, "
          f"{lengths.min():.2f}~{lengths.max():.2f}배로 바꿈")

    base = rank(queries, docs)
    broken = rank(queries, scaled)
    fixed = rank(queries, normalize(scaled))
    print("[상위 5개] 기준 = 길이 1 벡터의 내적(= 코사인)")
    print_row("기준: 길이 1, 내적", questions, base, base, chunks)
    print_row("길이 바꿈, 내적", questions, broken, base, chunks)
    print_row("길이 바꿈, 정규화 뒤 내적", questions, fixed, base, chunks)

    changed = [n for n in range(len(questions))
               if list(base[n]) != list(broken[n])]
    # 기준과 가장 많이 달라진 문항 하나를 자세히 본다
    worst = min(changed, key=lambda n: len(set(base[n]) & set(broken[n])))
    scores = queries @ docs.T
    print_detail(worst, questions, scores, lengths, base, broken, chunks)
    print_cost(llm)


if __name__ == "__main__":
    main()
