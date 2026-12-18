"""검색 지표(4장): Hit@k, Recall@k, MRR@10, nDCG@10, 문서 단위 적중.

정답은 청크 번호가 아니라 문서 구간(근거)으로 적는다.
청크가 근거 구간을 충분히 덮으면 그 청크를 '정답 청크'로 본다.
  덮었다 = 겹친 글자 수 ≥ 0.5 × min(구간 길이, 청크 길이)
구간이 청크보다 길면 청크의 절반 이상이 구간 안에 있으면 된다.
값 근거(7장, value가 있는 구간): 파서마다 글자 위치가 달라지므로
  덮었다 = 같은 문서의 청크가 그 값을 담음(띄어쓰기·쉼표 무시)

대안 근거: group이 같은 구간들은 "어느 하나만 찾아도 된다".
그런 문항은 group마다 구간 하나씩 고른 조합을 모두 재고,
지표마다 가장 높은 값을 그 문항의 점수로 한다.
"""

import math
from itertools import product
from typing import Protocol

from ragkit.facts import contains

MIN_COVER = 0.5  # 겹침 기준(구간·청크 중 짧은 쪽의 50%)


class Span(Protocol):
    """doc_id·start·end가 있는 것(청크와 근거 구간 모두)."""

    doc_id: str
    start: int
    end: int


def overlap(a: Span, b: Span) -> int:
    """같은 문서에서 두 구간이 겹친 글자 수."""
    if a.doc_id != b.doc_id:
        return 0
    return max(0, min(a.end, b.end) - max(a.start, b.start))


def covers(chunk: Span, span: Span, min_cover: float = MIN_COVER) -> bool:
    """청크가 근거 구간을 덮었나. min_cover=0이면 1자만 겹쳐도 덮음."""
    value = getattr(span, "value", None)
    if value:  # 값 근거: 위치를 보지 않는다
        return chunk.doc_id == span.doc_id and contains(chunk.text, value)
    shorter = min(span.end - span.start, chunk.end - chunk.start)
    need = max(1, min_cover * shorter)
    return overlap(chunk, span) >= need


def coverage(
    ranked: list[Span], spans: list[Span], min_cover: float = MIN_COVER
) -> list[set[int]]:
    """순위마다 그 청크가 덮은 근거 번호들. [{0}, set(), {0, 1}, …]"""
    return [
        {n for n, span in enumerate(spans) if covers(c, span, min_cover)}
        for c in ranked
    ]


def hit_at_k(covered: list[set[int]], k: int) -> float:
    """상위 k개 중 근거를 하나라도 덮은 청크가 있으면 1."""
    return float(any(covered[:k]))


def recall_at_k(covered: list[set[int]], n_spans: int, k: int) -> float:
    """상위 k개가 덮은 근거 구간의 비율(찾은 정답 / 전체 정답)."""
    found = set().union(*covered[:k])
    return len(found) / n_spans


def mrr_at_k(covered: list[set[int]], k: int = 10) -> float:
    """첫 정답 청크 순위의 역수. 상위 k개에 없으면 0."""
    for rank, hit in enumerate(covered[:k], 1):
        if hit:
            return 1 / rank
    return 0.0


def ndcg_at_k(covered: list[set[int]], n_relevant: int, k: int = 10) -> float:
    """이진 관련도 nDCG. i번째 정답 청크는 1/log2(i+1)만큼 센다.

    n_relevant: 전체 청크 중 정답 청크 수(이상적인 순서를 만들 때 씀).
    """
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, hit in enumerate(covered[:k], 1) if hit
    )
    ideal = sum(1 / math.log2(r + 1) for r in range(1, min(n_relevant, k) + 1))
    return dcg / ideal if ideal else 0.0


def doc_hit_at_k(ranked: list[Span], spans: list[Span], k: int) -> float:
    """정답 문서가 상위 k개에 하나라도 있으면 1(3장의 잣대)."""
    docs = {span.doc_id for span in spans}
    return float(any(c.doc_id in docs for c in ranked[:k]))


def alternatives(spans: list[Span]) -> list[list[Span]]:
    """group마다 구간 하나씩 고른 조합들. group이 없으면 [spans] 하나."""
    fixed: list[Span] = []
    groups: dict[str, list[Span]] = {}
    for span in spans:
        key = getattr(span, "group", None)  # 청크에는 group이 없다
        if key is None:
            fixed.append(span)
        else:
            groups.setdefault(key, []).append(span)
    return [fixed + list(pick) for pick in product(*groups.values())]


def score_item(
    ranked: list[Span], spans: list[Span], all_chunks: list[Span],
    ks: tuple[int, ...] = (1, 3, 5, 10), min_cover: float = MIN_COVER,
) -> dict[str, float]:
    """한 문항의 지표 전부. 대안 근거가 있으면 가장 좋은 조합의 값."""
    each = [score_spans(ranked, choice, all_chunks, ks, min_cover)
            for choice in alternatives(spans)]
    return {name: max(s[name] for s in each) for name in each[0]}


def score_spans(
    ranked: list[Span], spans: list[Span], all_chunks: list[Span],
    ks: tuple[int, ...], min_cover: float,
) -> dict[str, float]:
    """근거 구간이 정해진 한 조합의 지표. ranked는 검색 결과(위에서부터)."""
    covered = coverage(ranked, spans, min_cover)
    relevant = sum(bool(s) for s in coverage(all_chunks, spans, min_cover))
    scores = {f"hit@{k}": hit_at_k(covered, k) for k in ks}
    for k in ks:
        scores[f"recall@{k}"] = recall_at_k(covered, len(spans), k)
    scores["mrr@10"] = mrr_at_k(covered, 10)
    scores["ndcg@10"] = ndcg_at_k(covered, relevant, 10)
    scores["doc@5"] = doc_hit_at_k(ranked, spans, 5)
    return scores
