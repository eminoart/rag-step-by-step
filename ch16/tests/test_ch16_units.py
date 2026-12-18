"""16장 LangChain 판 부품(네트워크 없음): 나누기·캐시·답 형식."""

import json

import pytest

pytest.importorskip("langchain_core", reason="uv sync --group framework 필요")

from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration  # noqa: E402

from ragkit.config import MissingApiKeyError  # noqa: E402
from ragkit.cost import CostLog  # noqa: E402
from ragkit.framework_port import chain, chat, documents  # noqa: E402
from ragkit.framework_port.embeddings import (  # noqa: E402
    CachedEmbeddings, estimated,
)
from ragkit.labs.ch16_rules import (  # noqa: E402
    DEFAULT_SETTINGS, TUNED_SETTINGS,
)
from ragkit.parse import Doc  # noqa: E402

TEXT = ("# 상품 안내\n첫 줄입니다.\n\n제1조(목적) 이 약관은 예금에 관한 것"
        "입니다.\n제2조(이율) 연 3.0%를 드립니다.\n표 1. 수수료\n"
        "- 이체: 500원")
DOC = Doc("pds-01", "예금 설명서", TEXT,
          {"number": "PDS-01", "status": "current", "format": "md"})
OLD = Doc("old-01", "예금 설명서(옛 판)", "제1조 옛 내용",
          {"number": "PDS-01", "status": "superseded"})


def test_start_index_points_into_document():
    pieces = documents.split_documents(documents.to_documents([DOC]),
                                       40, 0, "조항")
    assert len(pieces) > 1
    for p in pieces:
        chunk = documents.to_chunk(p)
        assert TEXT[chunk.start:chunk.end] == p.page_content
        assert chunk.doc_id == "pds-01" and chunk.meta["number"] == "PDS-01"


def test_article_separators_cut_before_headings():
    pieces = documents.split_documents(documents.to_documents([DOC]),
                                       40, 0, "조항")
    starts = [p.page_content.split("\n")[0][:4] for p in pieces]
    assert "제1조(" in starts and "제2조(" in starts and "표 1." in starts


def test_default_splitter_keeps_small_document_whole():
    pieces = documents.split_documents(documents.to_documents([DOC]),
                                       4000, 200, "기본")
    assert [p.page_content for p in pieces] == [TEXT]


def test_latest_filter_and_ids():
    pieces = documents.split_documents(
        documents.to_documents([DOC, OLD]), 4000, 200, "기본")
    assert [documents.is_latest(p) for p in pieces] == [True, False]
    ids = [documents.piece_id(p) for p in pieces]
    assert ids == ["pds-01:0", "old-01:0"]


class FakeInner:
    def __init__(self):
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(("doc", list(texts)))
        return [[float(len(t)), 1.0] for t in texts]

    def embed_query(self, text):
        self.calls.append(("query", text))
        return [float(len(text)), 2.0]


def test_cached_embeddings_round_trip(tmp_path, monkeypatch):
    path = tmp_path / "emb.jsonl.gz"
    log = CostLog()
    emb = CachedEmbeddings(path, log, prefix=True)
    emb._inner = FakeInner()
    first = emb.embed_documents(["가나", "가나", "다"])
    assert emb._inner.calls == [("doc", ["title: none | text: 가나",
                                         "title: none | text: 다"])]
    again = CachedEmbeddings(path, CostLog(), prefix=True)  # 키 없이 재생
    assert again.embed_documents(["가나", "다"]) == [first[0], first[2]]
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    with pytest.raises(MissingApiKeyError):  # 질문은 접두어가 달라 새 글
        again.embed_query("가나")
    assert log.summary()["api_calls"] == 2  # 같은 글은 한 번만 부름


def test_estimated_tokens():
    assert estimated("가" * 100).input_tokens == 72


def message(text, reason="STOP"):
    return AIMessage(content=text, response_metadata={
        "finish_reason": reason},
        usage_metadata={"input_tokens": 10, "output_tokens": 5,
                        "total_tokens": 15})


def test_chat_cache_saves_only_finished(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "has_api_key", lambda: True)
    cache = chat.JsonlChatCache(tmp_path / "a.jsonl", CostLog())
    assert cache.lookup("p", "llm") is None
    cache.update("p", "llm", [ChatGeneration(message=message("{}"))])
    cache.update("q", "llm", [ChatGeneration(
        message=message("{", "MAX_TOKENS"))])
    got = cache.lookup("p", "llm")[0].message
    assert got.text == "{}" and cache.lookup("q", "llm") is None
    token = chat.ATTEMPT.set(1)  # 재시도는 다른 키
    try:
        assert cache.lookup("p", "llm") is None
    finally:
        chat.ATTEMPT.reset(token)
    assert cache.costs.summary()["api_calls"] == 2


def test_chat_cache_replay_only_stops_before_call(tmp_path, monkeypatch):
    monkeypatch.setattr(chat, "has_api_key", lambda: False)
    cache = chat.JsonlChatCache(tmp_path / "a.jsonl", CostLog())
    with pytest.raises(MissingApiKeyError):
        cache.lookup("p", "llm")


class FakeModel:
    """with_structured_output(include_raw=True)처럼 raw를 돌려준다."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def invoke(self, messages):
        self.seen.append((messages, chat.ATTEMPT.get()))
        return {"raw": message(self.replies.pop(0)), "parsed": None}


def port(settings, replies):
    pieces = documents.split_documents(documents.to_documents([DOC]),
                                       4000, 200, "기본")
    return chain.Port(settings, None, pieces, FakeModel(replies),
                      {"pds-01": "예금 설명서"})


def found():
    pieces = documents.split_documents(documents.to_documents([DOC]),
                                       4000, 200, "기본")
    return [(pieces[0], 0.9)]


GOOD = json.dumps({"sentences": [{"text": "연 3.0%를 드립니다.",
                                  "citations": [1]}], "refused": False},
                  ensure_ascii=False)
NO_CITE = json.dumps({"sentences": [{"text": "연 3.0%를 드립니다.",
                                     "citations": []}], "refused": False},
                     ensure_ascii=False)


def test_default_prompt_numbers_pieces_only():
    p = port(DEFAULT_SETTINGS, [GOOD])
    answer = p.answer("이율은?", found())
    messages, attempt = p.model.seen[0]
    system = messages.to_messages()[0].content
    assert system.startswith("Use the following pieces of context")
    assert "[1] # 상품 안내" in system and "pds-01" not in system
    assert answer.citations() == [1] and attempt == 0


def test_default_keeps_answer_without_citation():
    answer = port(DEFAULT_SETTINGS, [NO_CITE]).answer("이율은?", found())
    assert not answer.refused  # 기본값 칸은 형식 검사를 하지 않음


def test_tuned_prompt_and_retry():
    p = port(TUNED_SETTINGS, [NO_CITE, GOOD])
    answer = p.answer("이율은?", found())
    human = p.model.seen[0][0].to_messages()[1].content
    assert "[1] pds-01 예금 설명서" in human and "[규칙]" in human
    assert [a for _, a in p.model.seen] == [0, 1]  # 두 번째는 다른 키
    assert answer.retries == 1 and not answer.refused


def test_tuned_refuses_after_second_failure():
    answer = port(TUNED_SETTINGS, [NO_CITE, NO_CITE]).answer(
        "이율은?", found())
    assert answer.refused and answer.stage == "check"
