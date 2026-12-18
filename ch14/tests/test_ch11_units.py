"""11장·부록 ① 부품: 학습 쌍 읽기, 하드 네거티브, 누수 검사, 벡터 캐시.

모델·네트워크 없이 돈다(가짜 LLM, 작은 numpy 벡터).
"""

from dataclasses import dataclass

import numpy as np

from ragkit.cache import CachedLLM
from ragkit.embed import (
    E5_SMALL, OpenVectors, digest, load_vectors, save_vectors, tuned,
)
from ragkit.finetune.leak import (
    COSINE_CUT, NGRAM_CUT, drop_leaks, find_leaks, grams, jaccard,
)
from ragkit.finetune.negatives import (
    clean_negative, hard_negative, is_sibling, kind_of, shares_line,
)
from ragkit.finetune.pairs import (
    PER_CHUNK, Pair, build_prompt, make_pairs, parse_questions,
)


@dataclass
class Chunk:
    doc_id: str
    text: str


@dataclass
class Item:
    id: str
    question: str


TITLES = {
    "pds-09": "여울 체크카드 상품설명서",
    "pds-10": "여울 체크카드 플러스 상품설명서",
    "ter-09": "여울 체크카드 특약",
    "faq-02": "카드 자주 묻는 질문",
    "pds-02": "여울 정기예금 상품설명서",
}


# ---- 학습 쌍

def test_parse_questions_keeps_three_strings():
    text = '["가입 나이는?", " 한도는? ", "", 3, "해지는?", "넷째?"]'
    assert parse_questions(text) == ["가입 나이는?", "한도는?", "해지는?"]


def test_parse_questions_broken_json_is_empty():
    assert parse_questions("질문: 가입 나이는?") == []
    assert parse_questions('{"q": "가입 나이는?"}') == []


def test_build_prompt_has_title_count_and_text():
    prompt = build_prompt("여울 체크카드 상품설명서", "\n연회비 없음\n")
    assert "「여울 체크카드 상품설명서」" in prompt
    assert f"고객 질문 {PER_CHUNK}개" in prompt
    assert prompt.endswith("[조각]\n연회비 없음")


def test_make_pairs_ids_follow_chunk_order(fake_llm, tmp_path):
    fake_llm.reply = '["연회비는?", "포인트는?", "발급은?"]'
    llm = CachedLLM(fake_llm, tmp_path / "pairs.jsonl")
    chunks = [Chunk("pds-09", "연회비 없음"), Chunk("pds-02", "금리")]
    pairs = make_pairs(llm, chunks, TITLES)
    assert [p.id for p in pairs][:4] == ["c000-1", "c000-2", "c000-3",
                                         "c001-1"]
    assert pairs[3] == Pair("c001-1", "연회비는?", 1, "pds-02")
    assert fake_llm.generate_calls == 2


# ---- 하드 네거티브

def test_kind_and_sibling():
    assert kind_of("체크카드 플러스") == "카드"
    assert kind_of("26주적금") == "적금"
    assert kind_of(None) is None
    assert is_sibling("체크카드", "체크카드 플러스")
    assert is_sibling("체크카드", "신용카드 클래식")
    assert not is_sibling("체크카드", "체크카드")
    assert not is_sibling("체크카드", "정기예금")
    assert not is_sibling("체크카드", None)


CHUNKS = [Chunk("pds-09", "a"), Chunk("ter-09", "b"), Chunk("faq-02", "c"),
          Chunk("pds-10", "d"), Chunk("pds-02", "e")]


def test_hard_negative_prefers_sibling_product():
    # 순위: 정답 문서 → 같은 상품 특약 → FAQ → 형제 상품
    found = hard_negative("pds-09", [0, 1, 2, 3, 4], CHUNKS, TITLES)
    assert found == (3, "형제 상품")


def test_hard_negative_skips_same_product_when_possible():
    found = hard_negative("pds-09", [0, 1, 2, 4], CHUNKS, TITLES)
    assert found == (2, "다른 문서")


def test_hard_negative_same_product_last():
    found = hard_negative("pds-09", [0, 1], CHUNKS, TITLES)
    assert found == (1, "같은 상품 다른 문서")
    assert hard_negative("pds-09", [0], CHUNKS, TITLES) is None


def test_shares_line_needs_same_long_line():
    a = "연결 계좌: 여울 하루통장\n1. 개요\n연회비 없음"
    assert shares_line(a, "다른 줄\n  연결 계좌: 여울 하루통장  ")
    assert not shares_line(a, "1. 개요\n연회비 없음")  # 12자 이하
    assert not shares_line(a, "연결 계좌: 여울 하루통장 플러스")


SHARED = [Chunk("pds-09", "연결 계좌: 여울 하루통장"),
          Chunk("ter-09", "b"), Chunk("faq-02", "c"),
          Chunk("pds-10", "연결 계좌: 여울 하루통장"),
          Chunk("pds-02", "e"), Chunk("pds-10", "d")]


def test_clean_negative_skips_shared_line_candidate():
    positive = SHARED[0].text
    ranked = [0, 1, 2, 3, 4, 5]
    assert hard_negative("pds-09", ranked, SHARED, TITLES) == \
        (3, "형제 상품")  # 기본 동작은 그대로
    assert clean_negative("pds-09", ranked, SHARED, TITLES, positive) \
        == (5, "형제 상품")  # 다음 형제 상품 후보로
    assert clean_negative("pds-09", [0, 1, 2, 3, 4], SHARED, TITLES,
                          positive) == (2, "다른 문서")
    assert clean_negative("pds-09", [0, 3], SHARED, TITLES,
                          positive) is None


def test_clean_negative_looks_only_at_top():
    positive = SHARED[0].text
    ranked = [3] * 10 + [5]  # 11번째는 상위 10 밖
    assert clean_negative("pds-09", ranked, SHARED, TITLES,
                          positive) is None


# ---- 누수 검사

def test_grams_ignore_spaces_and_jaccard():
    assert grams("연 회비") == {"연회비"}
    assert jaccard(grams("연회비는 얼마"), grams("연회비는 얼마")) == 1.0
    assert jaccard(set(), set()) == 0.0


def unit(*rows):
    v = np.array(rows, dtype=float)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_find_leaks_by_ngram_and_by_embedding():
    evals = [Item("f001", "체크카드 연회비는 얼마인가요?"),
             Item("f002", "정기예금 중도해지 이율은?")]
    eval_vectors = unit([1, 0, 0], [0, 1, 0])
    pairs = [Pair("c000-1", "체크카드 연회비는 얼마인가요?", 0, "pds-09"),
             Pair("c000-2", "예금 깨면 이자 얼마 줘요", 0, "pds-02"),
             Pair("c000-3", "해외송금 수수료는?", 0, "pds-13")]
    vectors = unit([0, 0, 1], [0.1, 1, 0], [0, 0, 1])
    leaks = find_leaks(pairs, vectors, evals, eval_vectors)
    assert [(k.pair_id, k.eval_id, k.reason) for k in leaks] == [
        ("c000-1", "f001", "글자"), ("c000-2", "f002", "임베딩")]
    assert leaks[0].ngram >= NGRAM_CUT
    assert leaks[1].cosine >= COSINE_CUT
    assert [p.id for p in drop_leaks(pairs, leaks)] == ["c000-3"]


# ---- 오픈 모델 벡터 캐시

def test_digest_changes_with_prefix_and_text():
    chunks, questions = ["연회비 없음"], ["연회비는?"]
    plain = tuned(E5_SMALL, "e5", E5_SMALL.name)
    no_prefix = type(plain)("e5", plain.name, plain.revision)
    assert digest(plain, chunks, questions) != \
        digest(no_prefix, chunks, questions)
    assert digest(plain, chunks, questions) != \
        digest(plain, chunks, ["한도는?"])


def test_tuned_keeps_prefixes():
    model = tuned(E5_SMALL, "e5-small-ft", "models/e5-small-ft")
    assert (model.query_prefix, model.doc_prefix) == ("query: ",
                                                     "passage: ")
    assert model.revision is None and model.dim == 384


def test_vectors_round_trip(tmp_path):
    found = OpenVectors(unit([3, 4], [1, 0]), unit([0, 2]), 1.5, "cpu×4")
    path = tmp_path / "e5.npz"
    save_vectors(path, "abc", found)
    key, back = load_vectors(path)
    assert key == "abc" and back.index_seconds == 1.5
    assert np.allclose(back.chunks, found.chunks, atol=1e-3)
    assert np.allclose(np.linalg.norm(back.queries, axis=1), 1.0)


# ---- 코랩 노트북(부록 ①): 명령이 있고 차례가 맞나

def test_colab_notebook_runs_steps_in_order():
    import importlib
    import json
    import re
    from pathlib import Path

    path = Path(__file__).parents[1] / "notebooks" / \
        "appendix1_finetune_colab.ipynb"
    cells = json.loads(path.read_text("utf-8"))["cells"]
    code = "".join("".join(c["source"]) + "\n" for c in cells
                   if c["cell_type"] == "code")
    names = re.findall(r"python -m ragkit\.labs\.(\w+)", code)
    assert names == ["make_pairs", "hard_negatives", "train_embed",
                     "train_reranker", "train_embed", "leak_check",
                     "finetune_report"]
    for name in names:
        importlib.import_module(f"ragkit.labs.{name}")
    assert "--group finetune" in code
    assert "assert torch.cuda.is_available()" in code  # CPU면 멈춘다
    for after in ("train_embed", "train_reranker", "leak_check"):
        cell = next(c for c in code.split("\n") if c.startswith(
            f"!python -m ragkit.labs.{after}"))
        rest = code[code.index(cell):]
        assert rest.split("\n")[1].startswith("save_results(")
