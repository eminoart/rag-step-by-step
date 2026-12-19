"""두 검색 결과를 하나로 섞는다(8장).

  rrf       순위를 섞는다: 점수 = Σ 1 / (k + 순위)  (Cormack 외 2009)
  weighted  점수를 섞는다: 각자 0~1로 맞춘 뒤 α × 벡터 + (1 − α) × 키워드

입력은 검색기마다 [(청크 번호, 점수), …](위에서부터)이고,
출력도 같은 모양이다. 한쪽에만 있는 청크는 다른 쪽 몫이 0이다.
"""

RRF_K = 60  # 원 논문이 예비 실험에서 정하고 바꾸지 않은 값

Ranked = list[tuple[int, float]]


def rrf(rankings: list[Ranked], k: int = RRF_K) -> Ranked:
    """순위만 본다. 점수의 크기·단위는 쓰지 않는다."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (n, _) in enumerate(ranking, 1):
            fused[n] = fused.get(n, 0.0) + 1 / (k + rank)
    return ordered(fused)


def min_max(ranking: Ranked) -> dict[int, float]:
    """후보 안에서 가장 낮은 점수를 0, 가장 높은 점수를 1로."""
    scores = [s for _, s in ranking]
    low, high = min(scores), max(scores)
    if high == low:  # 후보가 하나이거나 점수가 모두 같으면 모두 1등
        return {n: 1.0 for n, _ in ranking}
    return {n: (s - low) / (high - low) for n, s in ranking}


def weighted(dense: Ranked, keyword: Ranked, alpha: float) -> Ranked:
    """α는 벡터 검색 비중(0이면 키워드만, 1이면 벡터만)."""
    a = min_max(dense) if dense else {}
    b = min_max(keyword) if keyword else {}
    fused = {n: alpha * a.get(n, 0.0) + (1 - alpha) * b.get(n, 0.0)
             for n in a.keys() | b.keys()}
    return ordered(fused)


def ordered(fused: dict[int, float]) -> Ranked:
    """점수가 큰 것부터. 같으면 청크 번호가 작은 것부터."""
    return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
