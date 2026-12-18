"""numpy 전수 검색(search.py)을 확인한다(네트워크 없음)."""

from pathlib import Path

import numpy as np
import pytest

from ragkit.cache import CachedLLM
from ragkit.labs.baseline import load_questions
from ragkit.llm import GeminiLLM
from ragkit.pipeline import (
    PipelineConfig, embed_chunks, read_docs, search, split_chunks,
)
from ragkit.search import dense_search, normalize, top_k

ROOT = Path(__file__).parents[1]


def test_normalize_makes_length_one():
    vectors = normalize([[3, 4], [10, 0], [0.6, 0.8]])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], [0.6, 0.8])  # 방향은 그대로


def test_normalize_keeps_zero_vector():
    vectors = normalize([[0, 0], [2, 0]])
    assert np.array_equal(vectors[0], [0, 0])  # 0으로 나누지 않는다


def test_normalize_single_vector():
    assert np.allclose(normalize([3, 4]), [0.6, 0.8])


def test_hand_calc_numbers():
    q = normalize([3, 4])
    docs = normalize([[4, 3], [10, 0], [0.6, 0.8]])
    assert np.allclose(docs @ q, [0.96, 0.6, 1.0])  # 손 계산한 코사인


def test_top_k_biggest_first():
    scores = np.array([0.1, 0.9, 0.3, 0.8, 0.5])
    assert list(top_k(scores, 3)) == [1, 3, 4]


def test_top_k_sorts_even_large_k():
    # argpartition은 큰 k개를 모으기만 한다. k가 크면 순서가 섞인다
    scores = np.random.default_rng(0).random(1000)
    best = top_k(scores, 500)
    assert list(best) == list(np.argsort(-scores)[:500])


def test_top_k_more_than_rows():
    assert list(top_k(np.array([0.2, 0.7]), 5)) == [1, 0]


def test_dense_search_equals_cosine_ranking():
    # v0(2장)의 코사인 + 전체 정렬과 같은 답이어야 한다
    rng = np.random.default_rng(1)
    raw = rng.standard_normal((300, 16)).astype(np.float32) * 3
    query = rng.standard_normal(16).astype(np.float32)
    cosine = raw @ query / (
        np.linalg.norm(raw, axis=1) * np.linalg.norm(query)
    )
    rows, scores = dense_search(normalize(query), normalize(raw), 5)
    assert list(rows) == list(np.argsort(-cosine)[:5])
    assert np.allclose(scores, cosine[rows], atol=1e-6)


def v0_search(llm, question, raw, chunks, k):
    """2장 v0의 검색 그대로(비교용)."""
    query = np.array(llm.embed([question], task="query").vectors[0])
    norms = np.linalg.norm(raw, axis=1) * np.linalg.norm(query)
    scores = raw @ query / norms
    return [chunks[i] for i in np.argsort(-scores)[:k]]


def test_new_search_matches_v0_on_policy_docs():
    """2장 캐시로 질문 10개를 검색해 v0와 같은 청크·순서인지(키 불필요)."""
    llm = CachedLLM(GeminiLLM(), ROOT / "cache" / "ch02-rag.jsonl")
    chunks = split_chunks(read_docs(ROOT / "data" / "policy"),
                          PipelineConfig())
    vectors = embed_chunks(llm, chunks)
    raw = np.array(
        [v for i in range(0, len(chunks), 50) for v in llm.embed(
            [c.text for c in chunks[i:i + 50]], task="document").vectors],
        dtype=np.float32,
    )
    for q in load_questions(ROOT / "data" / "questions" / "ch02.jsonl"):
        hits = search(llm, q["question"], vectors, chunks, 5)
        old = v0_search(llm, q["question"], raw, chunks, 5)
        assert [h.chunk for h in hits] == old, q["id"]


@pytest.mark.parametrize("k", [1, 5, 71])
def test_search_returns_k_sorted(k, fake_llm):
    from ragkit.pipeline import Chunk

    chunks = [Chunk("d", i, i + 1, "가" * (i + 1)) for i in range(71)]
    vectors = embed_chunks(fake_llm, chunks)
    hits = search(fake_llm, "질문", vectors, chunks, k)
    scores = [h.score for h in hits]
    assert len(hits) == k and scores == sorted(scores, reverse=True)
