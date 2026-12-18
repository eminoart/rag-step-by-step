"""10장 단위 테스트: 문맥 붙이기, 질문 고쳐 묻기, 판정 규칙(키 없이)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakeLLM

from ragkit.cache import CachedLLM
from ragkit.contextualize import (
    build_prompt, contexts, embed_with_context, with_context,
)
from ragkit.cost import CostLog, load_prices
from ragkit.labs import transform_runs
from ragkit.labs.transform_runs import (
    BUDGET, COST_CAP, Cell, choose, profile, ranked_by,
)
from ragkit.query import N_MULTI, QueryTransformer, parse_texts


# ---- 단가: 정해진 날부터 바뀌는 값

def test_prices_change_on_2027():
    now, later = load_prices(), load_prices("2027-01-01")
    assert now["gemini-3.8-flash"] == {"input": 0.75, "output": 3.75}
    assert later["gemini-3.8-flash"] == {"input": 1.50, "output": 7.50}
    assert later["gemini-3.5-flash-lite"] == now["gemini-3.5-flash-lite"]
    assert load_prices("2026-12-31") == now


# ---- 문맥 붙이기

def test_prompt_puts_document_before_chunk():
    prompt = build_prompt("문서 전체", "조각 하나")
    assert prompt.index("문서 전체") < prompt.index("조각 하나")
    assert prompt.startswith("<문서>")


def test_contexts_one_call_per_chunk_and_cached(tmp_path):
    fake = FakeLLM()
    fake.reply = "이 조각은 가 문서의\n첫 부분이다."
    llm = CachedLLM(fake, tmp_path / "c.jsonl")
    docs = {"a": SimpleNamespace(text="가 문서")}
    chunks = [SimpleNamespace(doc_id="a", text="조각1"),
              SimpleNamespace(doc_id="a", text="조각2")]
    added = contexts(llm, docs, chunks)
    assert added == ["이 조각은 가 문서의 첫 부분이다."] * 2  # 한 줄로
    again = CachedLLM(FakeLLM(), tmp_path / "c.jsonl")
    assert contexts(again, docs, chunks) == added
    assert again.llm.generate_calls == 0


def test_context_goes_in_front_for_embedding(tmp_path):
    fake = FakeLLM()
    llm = CachedLLM(fake, tmp_path / "e.jsonl")
    chunks = [SimpleNamespace(doc_id="a", text="xx"),
              SimpleNamespace(doc_id="b", text="y")]
    vectors = embed_with_context(llm, chunks, ["문맥", "문맥"])
    assert with_context("문맥", "xx") == "문맥\nxx"
    assert vectors.shape == (2, 3)
    assert fake.embed_calls == 2  # 문서마다 따로 보낸다
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)


# ---- 질문 고쳐 묻기

@pytest.mark.parametrize("kind, output, texts, status", [
    ("rewrite", " 고친  질문 ", ["고친 질문"], "그대로"),
    ("rewrite", "", ["원 질문"], "깨짐"),
    ("hyde", "가짜\n답", ["가짜 답"], "그대로"),
    ("multi", '{"queries": ["가", "나", "다", "라"]}', ["가", "나", "다"],
     "그대로"),
    ("multi", '{"queries": ["가", 3, " "]}', ["가"], "그대로"),
    ("multi", '{"queries": []}', ["원 질문"], "깨짐"),
    ("multi", "가, 나, 다", ["원 질문"], "깨짐"),
])
def test_parse_texts(kind, output, texts, status):
    assert parse_texts(kind, output, "원 질문") == (texts, status)


def transformer(tmp_path, kind, reply):
    fake = FakeLLM()
    fake.reply = reply
    embed = CachedLLM(FakeLLM(), tmp_path / "e.jsonl")
    log = CostLog()
    return QueryTransformer(kind, embed, log, tmp_path / "q.jsonl",
                            fake), fake, log


def test_transform_saves_time_and_replays(tmp_path):
    reply = json.dumps({"queries": ["가", "나나", "다다다"]})
    tf, _, log = transformer(tmp_path, "multi", reply)
    done = tf.transform("질문")
    assert done.texts == ["가", "나나", "다다다"]
    assert done.vectors.shape == (N_MULTI, 3)
    record = json.loads((tmp_path / "q.jsonl").read_text("utf-8"))
    assert record["embed_tokens"] == 15  # 가짜 임베딩: 글마다 5
    # 추가 지연은 바꾸기 호출만(새 글 임베딩은 원 질문 임베딩 대신)
    assert done.seconds == record["seconds"]
    assert "embed_seconds" in record  # 임베딩 시간도 따로 남긴다
    assert done.usd == pytest.approx((10 * 0.30 + 20 * 2.50
                                      + 15 * 0.20) / 1e6)
    again, fake2, _ = transformer(tmp_path, "multi", "무시됨")
    assert again.transform("질문").texts == done.texts
    assert fake2.generate_calls == 0
    assert log.summary()["api_calls"] >= 1


def test_hyde_embeds_as_document(tmp_path):
    tf, _, _ = transformer(tmp_path, "hyde", "가짜 답")
    tf.transform("질문")
    lines = (tmp_path / "e.jsonl").read_text("utf-8").splitlines()
    sent = json.loads(lines[0])["input"]
    assert sent == "가짜 답"
    assert tf.kind.task == "document"


def test_cut_answer_is_not_saved(tmp_path):
    tf, fake, _ = transformer(tmp_path, "rewrite", "고친")
    fake.finish_reason = "MAX_TOKENS"
    tf.transform("질문")
    assert not (tmp_path / "q.jsonl").exists()


# ---- 검색: 벡터 여럿이면 RRF

def test_ranked_by_single_and_fused():
    chunks = np.eye(3)
    one = ranked_by(chunks, np.array([[0.0, 1.0, 0.0]]), n=3)
    assert [k for k, _ in one] == [1, 0, 2]
    two = ranked_by(chunks, np.array([[0.0, 1.0, 0.0],
                                      [0.0, 0.9, 1.0]]), n=3)
    assert two[0][0] == 1  # 두 목록 모두 위쪽
    assert two[0][1] == pytest.approx(1 / 61 + 1 / 62)


# ---- 판정 규칙(결과 전에 정함)

def cell(side, seconds=0.0, usd=0.0, name="x"):
    run = SimpleNamespace(recipe=SimpleNamespace(name=name))
    return Cell(run, [seconds] * 20, [usd] * 20, side)


def fake_intervals(monkeypatch, lows):
    """칸 이름별 구간 아래 끝(두 지표 같게)."""
    def paired(base, run, metric):
        return SimpleNamespace(low=lows[run.recipe.name])
    monkeypatch.setattr(transform_runs, "paired_ci", paired)


def test_query_side_needs_latency_and_cost(monkeypatch):
    fake_intervals(monkeypatch, {"q": 0.01})
    ok = cell("질문 쪽", BUDGET, COST_CAP / 2000, "q")
    assert transform_runs.passes(None, ok)[0]
    slow = cell("질문 쪽", BUDGET + 0.01, 0.0, "q")
    assert not transform_runs.passes(None, slow)[0]
    pricey = cell("질문 쪽", 0.1, COST_CAP / 1000 + 1e-6, "q")
    assert not transform_runs.passes(None, pricey)[0]


def test_document_side_only_needs_rank(monkeypatch):
    fake_intervals(monkeypatch, {"c": 0.01, "d": 0.0})
    assert transform_runs.passes(None, cell("문서 쪽", name="c"))[0]
    assert not transform_runs.passes(None, cell("문서 쪽", name="d"))[0]


def test_choose_none_or_single(monkeypatch):
    fake_intervals(monkeypatch, {"a": -0.1, "b": 0.02, "both": 0.5})
    a, b = cell("질문 쪽", name="a"), cell("문서 쪽", name="b")
    both = cell("둘 다", name="both")
    assert choose(None, [a], both) is None
    assert choose(None, [a, b], both) is b  # 하나만 통과: 겹쳐 보지 않음


def test_choose_overlap_only_when_it_beats_best(monkeypatch):
    q = cell("질문 쪽", 0.5, 0.001, "q")
    c = cell("문서 쪽", name="c")
    both = cell("둘 다", 0.5, 0.001, "both")
    monkeypatch.setattr(transform_runs, "passes", lambda base, x: (True,
                                                                  {}))
    monkeypatch.setattr(transform_runs, "best_query", lambda cells: q)
    beats = {"yes": True}
    monkeypatch.setattr(transform_runs, "rank_ok",
                        lambda top, new: (beats["yes"], {}))
    assert choose(None, [q, c], both) is both
    beats["yes"] = False
    assert choose(None, [q, c], both) is c  # 더 싼 쪽(질문당 $0)


# ---- 평가 세트 모양 세기

def test_profile_rules():
    items = [
        SimpleNamespace(id="a", question="금리 얼마?", tags={}),
        SimpleNamespace(id="b", question="OTP 등록하면 하루 이체 한도는 "
                        "얼마까지 늘어나나요?", tags={"style": "real"}),
        SimpleNamespace(id="c", question="그럼 정기예금은 중도해지하면 "
                        "이율이 어떻게 되나요?", tags={}),
    ]
    found = profile(items)
    assert found["짧은 질문"] == ["a"]
    assert found["줄임말"] == ["b"]
    assert found["이어 묻기"] == ["c"]
    assert found["대화체"] == ["b"]
