"""2차원 벡터로 내적·길이·코사인을 손으로 계산하고 numpy로 확인한다(3장).

uv run python -m ragkit.labs.hand_calc

키도 API도 필요 없다. 식 세 줄:
  내적    q·d = q1×d1 + q2×d2
  길이    |d| = √(d1² + d2²)
  코사인  cos = q·d / (|q| × |d|)
"""

import math

import numpy as np

from ragkit.search import normalize

QUERY = (3, 4)
DOCS = {"A": (4, 3), "B": (10, 0), "C": (0.6, 0.8)}


def num(x: float) -> str:
    """3.0은 3으로, 0.6은 0.6으로."""
    return f"{x:g}"


def by_hand(q, d) -> tuple[float, float, float]:
    """식 세 줄을 그대로 옮긴 계산."""
    dot = q[0] * d[0] + q[1] * d[1]
    length = math.sqrt(d[0] ** 2 + d[1] ** 2)
    cos = dot / (math.sqrt(q[0] ** 2 + q[1] ** 2) * length)
    return dot, length, cos


def print_by_hand() -> dict[str, tuple[float, float, float]]:
    q = QUERY
    q_len = math.sqrt(q[0] ** 2 + q[1] ** 2)
    print(f"[질문] q = ({num(q[0])}, {num(q[1])}), "
          f"길이 √({num(q[0])}² + {num(q[1])}²) = {num(q_len)}")
    print("[손 계산]")
    results = {}
    for name, d in DOCS.items():
        dot, length, cos = by_hand(q, d)
        results[name] = (dot, length, cos)
        print(f"  {name} ({num(d[0])}, {num(d[1])})")
        print(f"    내적   {num(q[0])}×{num(d[0])} + {num(q[1])}×{num(d[1])}"
              f" = {num(round(dot, 6))}")
        print(f"    길이   √({num(d[0])}² + {num(d[1])}²) = {num(length)}")
        print(f"    코사인 {num(round(dot, 6))} / ({num(q_len)} × "
              f"{num(length)}) = {cos:.2f}")
    return results


def order(names: list[str], values) -> str:
    pairs = sorted(zip(names, values), key=lambda p: -p[1])
    return " > ".join(name for name, _ in pairs)


def main() -> None:
    results = print_by_hand()
    names = list(DOCS)
    print("[순위]")
    print(f"  내적이 큰 순   {order(names, [r[0] for r in results.values()])}")
    print(f"  코사인이 큰 순 {order(names, [r[2] for r in results.values()])}")

    q = np.array(QUERY, dtype=np.float32)
    docs = np.array(list(DOCS.values()), dtype=np.float32)
    print("[numpy로 확인]")
    print(f"  내적            {np.round(docs @ q, 2)}")
    print(f"  길이            {np.round(np.linalg.norm(docs, axis=1), 2)}")
    cosine = docs @ q / (np.linalg.norm(docs, axis=1) * np.linalg.norm(q))
    print(f"  코사인          {np.round(cosine, 2)}")
    print(f"  정규화 뒤 내적  {np.round(normalize(docs) @ normalize(q), 2)}")


if __name__ == "__main__":
    main()
