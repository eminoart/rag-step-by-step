"""16장 판정 규칙(결과 전 커밋)과 숨은 기본값 후보를 확인한다.

LangChain 기본값 칸이 정말 설치한 판의 기본값인지도 여기서 본다
(framework 그룹이 없으면 그 테스트만 건너뜀).
"""

import hashlib
import inspect
from pathlib import Path

import pytest

from ragkit.eval.bootstrap import Interval
from ragkit.labs import ch16_rules as rules

RULES_FILE = Path(rules.__file__)
RULES_SHA = ("b27809dc011a91ff02bee2cfb44e9b1a"
             "93d83bdd3b212e9395afef236d5b36f5")  # 커밋 7d08d1e0
SAME = Interval(0.0, -0.05, 0.05)
UP = Interval(0.06, 0.01, 0.12)


def test_rules_file_unchanged_since_commit():
    digest = hashlib.sha256(RULES_FILE.read_bytes()).hexdigest()
    assert digest == RULES_SHA


def test_ladder_ends_at_tuned_settings():
    steps = rules.ladder()
    assert [s.number for s, _ in steps] == [1, 2, 3, 4, 5, 6, 7]
    assert steps[-1][1] == rules.TUNED_SETTINGS
    t = rules.TUNED_SETTINGS
    assert (t.chunk_size, t.chunk_overlap, t.separators, t.k) == \
        (500, 0, "조항", 5)
    assert t.latest_only and t.embed_prefix and t.check_retry
    assert t.prompt == "ragkit" and not t.ragkit_chunks
    assert rules.DIAGNOSTIC_SETTINGS.ragkit_chunks


def test_each_step_changes_one_candidate():
    prev = rules.DEFAULT_SETTINGS
    for step, settings in rules.ladder():
        changed = {k for k in vars(settings)
                   if getattr(settings, k) != getattr(prev, k)}
        assert changed == set(step.change)
        prev = settings


def test_verdict_rules():
    same = {m: SAME for m in rules.JUDGED}
    up = same | {"correct": UP}
    assert rules.indistinct(same) and not rules.indistinct(up)
    assert rules.verdict(same, up) == "기본값으로 재현 성공"
    assert rules.verdict(up, same) == "맞춤으로 재현 성공"
    assert rules.verdict(up, up) == "맞춤도 구분됨: 남은 차이 보고"
    assert rules.run_ladder(up) and not rules.run_ladder(same)
    assert rules.run_diagnostic(up) and not rules.run_diagnostic(same)
    assert rules.made_difference(up)


def test_budget_and_faithfulness_scope():
    assert rules.grades_faithfulness(rules.TUNED, over_budget=True)
    assert rules.grades_faithfulness(rules.DEFAULT)
    assert not rules.grades_faithfulness(rules.DEFAULT, over_budget=True)
    assert not rules.grades_faithfulness(rules.DIAGNOSTIC)
    assert rules.over_budget(2.9, 0.2) and not rules.over_budget(1.0, 1.0)


# ---- 설치한 LangChain 판의 기본값(숨은 기본값 후보의 왼쪽 값)

lc = pytest.importorskip("langchain_text_splitters",
                         reason="uv sync --group framework 필요")


def test_splitter_defaults_match_rules():
    from langchain_text_splitters import (
        RecursiveCharacterTextSplitter, TextSplitter,
    )
    sig = inspect.signature(TextSplitter.__init__).parameters
    d = rules.DEFAULT_SETTINGS
    assert sig["chunk_size"].default == d.chunk_size == 4000
    assert sig["chunk_overlap"].default == d.chunk_overlap == 200
    assert sig["add_start_index"].default is False
    assert RecursiveCharacterTextSplitter()._separators == \
        ["\n\n", "\n", " ", ""]


def test_retriever_k_default_is_4():
    from langchain_core.vectorstores import InMemoryVectorStore
    sig = inspect.signature(InMemoryVectorStore.similarity_search)
    assert sig.parameters["k"].default == rules.DEFAULT_SETTINGS.k == 4


def test_temperature_default_is_none_for_gemini_3():
    from langchain_google_genai import ChatGoogleGenerativeAI
    field = ChatGoogleGenerativeAI.model_fields["temperature"]
    assert field.default == 0.7  # 문서에 적힌 기본값
    model = ChatGoogleGenerativeAI(model=rules.ANSWER_MODEL,
                                   google_api_key="replay-only")
    assert model.temperature is None  # Gemini 3 이상이면 보내지 않음
    step = next(s for s in rules.LADDER if s.name == "온도")
    assert rules.same_already(step, model.temperature)


def test_embedding_task_type_cannot_be_turned_off(monkeypatch):
    """task_type=None을 줘도 RETRIEVAL_DOCUMENT/QUERY가 나간다."""
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    sent = []

    def fake(*, model, contents, config):
        sent.append(config.task_type)
        vector = type("E", (), {"values": [1.0]})
        return type("R", (), {"embeddings": [vector] * len(contents)})

    emb = GoogleGenerativeAIEmbeddings(model=rules.EMBED_MODEL,
                                       google_api_key="replay-only",
                                       task_type=None)
    monkeypatch.setattr(emb.client.models, "embed_content", fake)
    emb.embed_documents(["가"])
    emb.embed_query("나")
    assert sent == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]
