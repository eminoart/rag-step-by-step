"""7장 청킹(chunk.py)·줄인 벡터 캐시·값 근거·judge-v2 동결."""

import numpy as np

from ragkit.cache import CachedLLM, pack, unpack
from ragkit.chunk import (
    ChunkConfig, cite_label, sentences, split, structure_spans,
)
from ragkit.eval.evalset import Evidence
from ragkit.eval.judge import Judge, frozen_v2
from ragkit.eval.retrieval_metrics import covers
from ragkit.labs.fintech import latest
from ragkit.parse import Doc
from ragkit.pipeline import Chunk

TERMS = """# 예금 약관
문서 번호: TRM-01
판: 2026-10판
시행일: 2026-10-01
## 제1조 (목적)
이 약관은 예금 거래에 적용한다. 회사는 약관을 게시한다.
## 제2조 (이자)
① 이자는 매일 잔액에 금리를 곱해 계산한다.
② 이자는 매월 말에 지급한다. 세금을 뗀 뒤 지급한다.
## 제3조 (해지)
고객은 언제든지 해지할 수 있다.
"""
META = {"number": "TRM-01", "version": "2026-10판",
        "effective": "2026-10-01", "status": "current", "format": "md"}


def doc(text=TERMS, meta=META, doc_id="ter-01"):
    return Doc(doc_id, "예금 약관", text, dict(meta))


def test_sentences_do_not_split_numbers():
    spans = sentences("표 1. 금리\n1. 상품 개요\n연 2.85%이다. 끝.")
    texts = ["표 1. 금리\n1. 상품 개요\n연 2.85%이다. 끝."[s:e]
             for s, e in spans]
    assert texts == ["표 1. 금리", "1. 상품 개요", "연 2.85%이다.", "끝."]


def test_fixed_chunks_respect_size_and_overlap():
    chunks = split([doc()], ChunkConfig("fixed", 100, 20))
    assert all(len(c.text) <= 100 for c in chunks)
    assert chunks[1].start == 80  # 100 − 20
    assert chunks[-1].end == len(TERMS)


def test_sentence_chunks_end_at_sentence():
    chunks = split([doc()], ChunkConfig("sentence", 80, 20))
    assert all(TERMS[c.end - 1] in ".)\n" or c.end == len(TERMS)
               or TERMS[c.end] in " \n" for c in chunks)
    assert len({c.start for c in chunks}) == len(chunks)  # 같은 청크 없음


def test_structure_chunks_start_at_heading_and_carry_meta():
    chunks = split([doc()], ChunkConfig("structure", 80))
    second = [c for c in chunks if "제2조" in c.text][0]
    assert second.text.startswith("## 제2조")
    assert second.meta["section"] == "제2조 (이자)"
    assert second.meta["version"] == "2026-10판"
    assert cite_label(second) == "TRM-01 · 2026-10판 · 제2조 (이자)"


def test_long_article_pieces_repeat_heading():
    long = "## 제9조 (긴 조)\n" + "\n".join(f"{n}번 문장이다." * 3
                                         for n in range(10))
    spans = structure_spans(long, 120)
    later = [s for s in spans if len(s) == 3 and s[2]]
    assert later and later[0][2] == "제9조 (긴 조)\n"
    chunks = split([doc(long)], ChunkConfig("structure", 120))
    assert all(c.text.startswith("제9조") or c.text.startswith("## 제9조")
               for c in chunks)


def test_pdf_chunks_get_page(fake_llm):
    text = "1쪽 글이다.\n\n2쪽 글이다."
    meta = META | {"format": "pdf", "page_starts": [0, 9]}
    chunks = split([doc(text, meta)], ChunkConfig("fixed", 5, 0))
    assert [c.meta["page"] for c in chunks] == [1, 1, 2, 2]


def test_semantic_needs_llm_and_runs_with_fake(fake_llm):
    chunks = split([doc()], ChunkConfig("semantic", 120), fake_llm)
    assert chunks and chunks[-1].end == len(TERMS.rstrip())
    assert fake_llm.embed_calls == 1  # 문서 하나 = 문장 50개 이하


def test_latest_drops_superseded():
    old = Chunk("old-01", 0, 1, "a")
    chunks = [split([doc()], ChunkConfig())[0],
              split([doc(meta=META | {"status": "superseded"},
                         doc_id="old-01")], ChunkConfig())[0], old]
    assert latest(chunks) == [0, 2]  # 메타데이터 없는 청크는 남김


def test_value_evidence_ignores_position():
    span = Evidence("rte-01", 0, 10, "", value="연 2.85%")
    hit = Chunk("rte-01", 500, 900, "- 여울 정기예금: 기본금리 연 2.85%")
    other = Chunk("rte-02", 0, 10, "연 2.85%")
    assert covers(hit, span) and not covers(other, span)


def test_compact_vectors_round_trip():
    v = np.random.default_rng(0).normal(size=3072)
    v = (v / np.linalg.norm(v)).tolist()
    back = unpack(pack(v))
    assert len(pack(v)) < 8300
    assert np.dot(v, back) > 0.9999


def test_compact_cache_replays_vectors(fake_llm, tmp_path):
    path = tmp_path / "c.jsonl"
    first = CachedLLM(fake_llm, path, compact=True)
    a = first.embed(["연차", "출장비"]).vectors
    again = CachedLLM(fake_llm, path, compact=True)
    b = again.embed(["연차", "출장비"]).vectors
    assert fake_llm.embed_calls == 1
    assert np.allclose(a, b, rtol=1e-3)
    assert '"output": ["' in path.read_text()  # 숫자 목록이 아니라 글


def test_judge_v2_hash_is_frozen(fake_llm, tmp_path):
    fake_llm.model = "gemini-3.8-flash"
    fake_llm.gen_config = {"thinking_config": {"thinking_level": "low"},
                           "response_mime_type": "application/json"}
    v2 = frozen_v2(Judge(CachedLLM(fake_llm, tmp_path / "j.jsonl")))
    assert v2.version == "judge-v2"
    assert v2.prompt_hash() == "069a208012ba"
