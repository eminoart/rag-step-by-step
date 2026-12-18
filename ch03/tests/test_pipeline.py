"""v0 파이프라인 다섯 함수를 가짜 공급자로 확인한다(네트워크 없음)."""

from pathlib import Path

import numpy as np

from conftest import FakeLLM
from ragkit.index import index_meta, load_index, save_index
from ragkit.llm import Embeddings, Usage
from ragkit.pipeline import (
    Chunk, Doc, Hit, PipelineConfig, answer, embed_chunks, read_docs,
    search, split_chunks,
)

ROOT = Path(__file__).parents[1]
MD = """---
id: reg-99
title: 시험 규정
synthetic: 가상의 회사 문서
---

# 시험 규정

연차는 3영업일 전까지 신청한다.
"""
HTML = """<!DOCTYPE html><html><head>
<meta name="doc-id" content="faq-99">
<meta name="doc-title" content="시험 FAQ">
<meta name="synthetic" content="가상의 회사 문서">
<title>시험 FAQ</title></head><body>
<nav>위키 홈 › 시험 FAQ</nav>
<h2>Q. 재택은 며칠?</h2><p>주 <b>3일</b>까지입니다.</p>
<script>var x = 1;</script>
</body></html>"""


def test_read_markdown_drops_front_matter(tmp_path):
    (tmp_path / "a.md").write_text(MD, "utf-8")
    [doc] = read_docs(tmp_path)
    assert (doc.id, doc.title) == ("reg-99", "시험 규정")
    assert doc.text.startswith("# 시험 규정")
    assert "가상" not in doc.text  # 머리말은 본문이 아니다


def test_read_html_keeps_text_only(tmp_path):
    (tmp_path / "b.html").write_text(HTML, "utf-8")
    [doc] = read_docs(tmp_path)
    assert (doc.id, doc.title) == ("faq-99", "시험 FAQ")
    assert doc.text.splitlines() == [
        "위키 홈 › 시험 FAQ", "Q. 재택은 며칠?", "주 3일까지입니다.",
    ]


def test_read_docs_skips_other_files(tmp_path):
    (tmp_path / "a.md").write_text(MD, "utf-8")
    (tmp_path / "memo.txt").write_text("무시", "utf-8")
    assert len(read_docs(tmp_path)) == 1


def test_chunks_overlap_and_keep_positions():
    doc = Doc("d", "t", "".join(str(i % 10) for i in range(1234)))
    chunks = split_chunks([doc], PipelineConfig())
    assert [(c.start, c.end) for c in chunks] == [
        (0, 500), (400, 900), (800, 1234),
    ]
    for c in chunks:
        assert doc.text[c.start:c.end] == c.text
    assert chunks[0].text[-100:] == chunks[1].text[:100]  # 겹침 100자


def test_short_doc_is_one_chunk():
    chunks = split_chunks([Doc("d", "t", "짧은 글")], PipelineConfig())
    assert [(c.start, c.end) for c in chunks] == [(0, 4)]


def test_embed_chunks_in_batches(fake_llm):
    chunks = [Chunk("d", 0, 1, "가") for _ in range(120)]
    vectors = embed_chunks(fake_llm, chunks)
    assert vectors.shape == (120, 3)
    assert vectors.dtype == np.float32
    assert fake_llm.embed_calls == 3  # 50 + 50 + 20


class DirectionLLM(FakeLLM):
    """'연차'가 들어가면 x축, 아니면 y축 벡터."""

    def embed(self, texts, *, task="document"):
        vectors = [[1.0, 0.0] if "연차" in t else [0.0, 1.0]
                   for t in texts]
        return Embeddings(vectors, self.embed_model, Usage(1))


def test_search_returns_top_k_by_cosine():
    chunks = [Chunk("a", 0, 2, "출장"), Chunk("b", 0, 2, "연차"),
              Chunk("c", 0, 2, "장비")]
    llm = DirectionLLM()
    vectors = embed_chunks(llm, chunks)
    hits = search(llm, "연차 기한?", vectors, chunks, k=2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_id == "b"
    assert np.isclose(hits[0].score, 1.0)


def test_answer_puts_chunks_before_question(fake_llm):
    hits = [Hit(Chunk("a", 0, 4, "제4조 3영업일"), 0.9)]
    result = answer(fake_llm, "연차 기한?", hits)
    prompt = result.text
    assert "[문서 1]\n제4조 3영업일" in prompt
    assert prompt.index("3영업일") < prompt.index("연차 기한?")


def test_index_round_trip(tmp_path, fake_llm):
    chunks = [Chunk("a", 0, 2, "연차"), Chunk("b", 5, 9, "출장비")]
    vectors = np.array([[1, 0], [0, 1]], dtype=np.float32)
    meta = index_meta(fake_llm, PipelineConfig())
    save_index(tmp_path / "ix", vectors, chunks, meta)
    loaded, loaded_chunks, head = load_index(tmp_path / "ix")
    assert np.array_equal(loaded, vectors)
    assert loaded_chunks == chunks
    assert head["dim"] == 3 and head["chunks"] == 2
    assert head["prefix"]["query"] == "task: search result | query: "


def test_policy_folder_reads_36_docs():
    docs = read_docs(ROOT / "data" / "policy")
    assert len(docs) == 36
    assert len({d.id for d in docs}) == 36
    assert all("가상" not in d.text for d in docs)


def test_chunks_lab_prints_positions(monkeypatch, capsys):
    from ragkit.labs import chunks as chunks_lab

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr("sys.argv", ["chunks", "reg-01"])
    chunks_lab.main()
    out = capsys.readouterr().out
    assert "reg-01 0–500" in out and "reg-01 400–" in out
