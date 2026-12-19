"""8장 부품을 확인한다: 토큰화, BM25 식, RRF·가중합(네트워크 없음)."""

import math

import numpy as np
import pytest

from ragkit.search import dense_search, normalize, top_k
from ragkit.search.bm25 import (
    BM25, idf, inverted_index, morph_tokens, pos_tokens, protected,
    space_tokens, tokenize,
)
from ragkit.search.hybrid import min_max, rrf, weighted


# ---- 옛 import 경로(3장 search.py)

def test_old_import_path_still_works():
    from ragkit.search.dense import dense_search as moved
    assert moved is dense_search
    assert callable(normalize) and callable(top_k)


# ---- 토큰화

def test_space_splits_only_on_spaces():
    assert space_tokens("대출이자를 미리") == ["대출이자를", "미리"]
    assert space_tokens("대출이자") != space_tokens("대출 이자")


def test_morph_joins_spacing_variants():
    assert pos_tokens("대출이자") == pos_tokens("대출 이자") == \
        ["대출", "이자"]
    assert "를" in morph_tokens("대출이자를")  # 형태소 전부는 조사도


def test_pos_drops_particles_and_endings():
    tokens = pos_tokens("중도해지 이율을 준다.")
    assert tokens == ["중도", "해지", "이율", "주"]


@pytest.mark.parametrize("mark, token", [
    ("제11조", "제11조"), ("제 6 조", "제6조"), ("②", "제2항"),
    ("[별표 1]", "별표1"), ("3.25%", "3.25%"),
    # 9장에서 더함: 질문 쪽 표기
    ("11조", "제11조"), (" 2항", "제2항"), ("별표 1", "별표1"),
    ("3.25 %", "3.25%"), ("3.25퍼센트", "3.25%"),
])
def test_protected_marks(mark, token):
    assert protected(mark) == token


def test_article_numbers_stay_whole():
    query = pos_tokens("기본약관 제11조 제2항")
    doc = pos_tokens("## 제11조 (중도해지)\n② 만기 전에 해지하면")
    assert {"제11조", "제2항"} <= set(query)
    assert {"제11조", "제2항"} <= set(doc)  # ②도 제2항으로
    assert "제11조" not in pos_tokens("제11조", protect=False)


def test_user_dict_keeps_product_name(tmp_path):
    path = tmp_path / "dict.txt"
    path.write_text("# 주석\n정기예금 플러스\tNNP\n", encoding="utf-8")
    assert "정기예금 플러스" in pos_tokens("여울 정기예금 플러스", path)
    assert "정기예금 플러스" not in pos_tokens("여울 정기예금 플러스")


def test_unknown_tokenizer():
    with pytest.raises(ValueError, match="how는"):
        tokenize("글", "jamo")


# ---- BM25

DOCS = [["중도해지", "이율", "경과", "기간별", "이율", "표"],
        ["만기", "후", "이율", "기본금리", "50%"],
        ["중도해지", "신청", "앱", "중도해지", "수수료", "없음",
         "중도해지", "확인"]]


def test_inverted_index_counts():
    index = inverted_index(DOCS)
    assert index["중도해지"] == {0: 1, 2: 3}
    assert index["이율"] == {0: 2, 1: 1}


def test_score_matches_hand_calculation():
    bm25 = BM25(DOCS)
    weight = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    fit = 1 - 0.75 + 0.75 * 6 / np.mean([6, 5, 8])
    expect = weight * 1 / (1 + 1.2 * fit)
    assert bm25.term_score("중도해지")[0] == pytest.approx(expect)
    assert bm25.term_score("중도해지")[1] == 0


def test_idf_never_negative():
    assert idf(10, 10) > 0  # 모든 청크에 나와도
    assert idf(10, 1) > idf(10, 5)  # 드문 단어가 더 크다


def test_term_frequency_saturates():
    docs = [["a"] * n + ["x"] * (10 - n) for n in (1, 2, 4, 8)]
    s = BM25(docs, b=0).term_score("a")
    gains = np.diff(s)
    assert np.all(gains > 0) and np.all(np.diff(gains) < 0)


def test_b_zero_ignores_length():
    docs = [["a", "x"], ["a"] + ["x"] * 9]
    assert BM25(docs, b=0).term_score("a")[0] == \
        pytest.approx(BM25(docs, b=0).term_score("a")[1])
    s = BM25(docs, b=0.75).term_score("a")
    assert s[0] > s[1]  # 짧은 청크가 유리


def test_repeated_query_term_counts_once():
    bm25 = BM25(DOCS)
    assert np.allclose(bm25.scores(["이율", "이율"]), bm25.scores(["이율"]))


def test_search_skips_zero_scores():
    found = BM25(DOCS).search(["수수료"], 3)
    assert [n for n, _ in found] == [2]


# ---- 섞기

def test_rrf_uses_ranks_only():
    a = [(1, 100.0), (2, 50.0)]
    b = [(2, 0.9), (3, 0.1)]
    fused = dict(rrf([a, b], k=60))
    assert fused[2] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1] == pytest.approx(1 / 61)
    assert rrf([a, b])[0][0] == 2  # 양쪽에 다 나온 것이 위로


def test_min_max_and_flat_scores():
    assert min_max([(0, 3.0), (1, 1.0), (2, 2.0)]) == \
        {0: 1.0, 1: 0.0, 2: 0.5}
    # 9장에서 고침: 모두 같으면(후보 하나도) 모두 1등
    assert min_max([(0, 2.0), (1, 2.0)]) == {0: 1.0, 1: 1.0}
    assert min_max([(3, 5.0)]) == {3: 1.0}


def test_weighted_alpha_ends():
    dense = [(1, 0.8), (2, 0.7)]
    keyword = [(2, 9.0), (3, 1.0)]
    assert weighted(dense, keyword, 1.0)[0][0] == 1  # 벡터만
    assert weighted(dense, keyword, 0.0)[0][0] == 2  # 키워드만
    assert dict(weighted(dense, keyword, 0.5))[3] == 0.0


def test_user_dict_with_spaces_explains(tmp_path):
    path = tmp_path / "dict.txt"
    path.write_text("정기예금 플러스 NNP\n", encoding="utf-8")
    with pytest.raises(ValueError, match="탭 한 칸"):
        pos_tokens("여울 정기예금 플러스", path)
