"""13장 단위 테스트: 추적, 캐시 두 층, 버전만 바꾼 짝, 판정 규칙, 공급자.

네트워크·키가 필요 없다(가짜 공급자와 가짜 Ollama 응답).
"""

import json

import numpy as np
import pytest

from ragkit.answer_cache import (
    Entry, ExactCache, SemanticCache, normalize_question,
)
from ragkit.cost import CostLog, load_prices
from ragkit.generate import answer_with_citations, gen_config
from ragkit.labs import cache_stream as cs
from ragkit.labs.ops_rules import BASELINE, Candidate, checks, choose
from ragkit.labs.techdocs import version_of
from ragkit.llm import OllamaError, OllamaLLM
from ragkit.obs import Tracer, UncachedLLM, question_hash, usd_on
from ragkit.pipeline import Chunk, Hit

from conftest import FakeLLM

Q = "v1.35에서 사이드카 컨테이너도 리사이즈되나요?"


# ---- 추적

def test_trace_keeps_hash_not_text(tmp_path):
    tracer = Tracer(tmp_path / "t.jsonl")
    with tracer.trace(Q, "cfg", "gemini") as t:
        with t.span("search"):
            pass
    row = json.loads((tmp_path / "t.jsonl").read_text("utf-8"))
    assert row["q_sha"] == question_hash(Q) and row["q_len"] == len(Q)
    assert "question" not in row
    assert Q not in (tmp_path / "t.jsonl").read_text("utf-8")
    assert row["spans"][0]["name"] == "search"


def test_trace_keeps_text_only_when_asked():
    tracer = Tracer(keep_text=True)
    with tracer.trace(Q, "cfg", "gemini"):
        pass
    assert tracer.rows[0]["question"] == Q


def test_trace_records_error_and_reraises():
    tracer = Tracer()
    with pytest.raises(ValueError):
        with tracer.trace(Q, "cfg", "gemini"):
            raise ValueError("깨짐")
    assert tracer.rows[0]["status"] == "error"
    assert tracer.rows[0]["error"] == "ValueError"


def test_span_counts_live_calls_not_cache_hits():
    log = CostLog()
    llm = UncachedLLM(FakeLLM(), log)
    tracer = Tracer()
    with tracer.trace(Q, "cfg", "gemini") as t:
        with t.span("generate", log):
            llm.generate("a")
            llm.generate("a")  # 캐시가 없어 또 부른다
    span = tracer.rows[0]["spans"][0]
    assert span["calls"] == 2 and span["cached"] == 0
    assert span["input_tokens"] == 20 and span["output_tokens"] == 40
    assert span["usd"] == pytest.approx((20 * 0.30 + 40 * 2.50) / 1e6)


def test_usd_on_reprices_judge_model_in_2027():
    row = {"spans": [{"model": "gemini-3.8-flash", "calls": 1,
                      "input_tokens": 1_000_000, "output_tokens": 0}]}
    assert usd_on(row, load_prices()) == pytest.approx(0.75)
    assert usd_on(row, load_prices("2027-01-01")) == pytest.approx(1.50)


# ---- 캐시 두 층

def test_normalize_question_ignores_spaces_case_and_end_marks():
    assert normalize_question(" Pod  이란? ") == normalize_question(
        "pod 이란")
    assert normalize_question("１.35") == "1.35"  # 전각 숫자(NFKC)


def test_exact_cache_key_includes_config():
    a, b = ExactCache("설정A"), ExactCache("설정B")
    a.put("파드란?", Entry("k1", "답"))
    assert a.get("파드란") is not None
    assert b.get("파드란?") is None and a.key("x") != b.key("x")


def unit(*xs):
    v = np.array(xs, dtype=float)
    return v / np.linalg.norm(v)


def test_semantic_cache_threshold_is_inclusive():
    cache = SemanticCache(0.9, "cfg")
    cache.put("a", unit(1, 0), Entry("a", "답"))
    near = unit(np.cos(0.1), np.sin(0.1))  # 코사인 0.995
    far = unit(1, 1)  # 코사인 0.707
    assert cache.get("b", near).entry.source == "a"
    assert cache.get("c", far) is None
    edge = SemanticCache(float(unit(1, 0) @ near), "cfg")
    edge.put("a", unit(1, 0), Entry("a", "답"))
    assert edge.get("b", near) is not None


def test_semantic_cache_scope_keeps_versions_apart():
    cache = SemanticCache(0.9, "cfg", version_of)
    cache.put("v1.35 파드", unit(1, 0), Entry("k1", "답"))
    assert cache.get("v1.36 파드", unit(1, 0)) is None
    assert cache.get("1.35 버전 파드", unit(1, 0)) is not None


# ---- 버전만 바꾼 짝

@pytest.mark.parametrize("before, after", [
    ("v1.35에서 되나요?", "v1.36에서 되나요?"),
    ("1.36 버전 기준", "1.35 버전 기준"),
    ("1.35.2에서는", "1.36.2에서는"),
    ("버전1.36 문서", "버전1.35 문서"),
])
def test_swap_version(before, after):
    assert cs.swap_version(before) == after
    assert version_of(after) == cs.other(version_of(before))


def test_swap_version_leaves_units_and_other_versions():
    text = "1.36GB 메모리, v1.29 문서, 1.35배"
    assert cs.swap_version(text) == text


def served(qid, version, src_id=None, src_version=None):
    q = cs.Query(qid, "질문", version)
    src = cs.Query(src_id, "질문", src_version) if src_id else None
    return cs.Served(q, src, "semantic" if src else None, 0.97, 0.1)


def test_kind_splits_wrong_hits():
    same = {"k1": True, "k2": False}
    assert cs.kind(served("k1-v1", "v1.35"), same) is None  # 못 맞힘
    assert cs.kind(served("k1-v1", "v1.35", "k1", "v1.35"), same) is None
    assert cs.kind(served("k1", None, "k9", None), same) == "다른 문항"
    assert cs.kind(served("k1-swap", "v1.36", "k1", "v1.35"),
                   same) == "인용 버전 틀림"
    assert cs.kind(served("k2-swap", "v1.36", "k2", "v1.35"),
                   same) == "내용 틀림"


def test_e2e_exact_hit_skips_every_stage():
    row = {"spans": [{"name": "embed", "ms": 300.0},
                     {"name": "search", "ms": 4.0},
                     {"name": "generate", "ms": 600.0}]}
    hit = cs.Served(cs.Query("a", "q", None), cs.Query("b", "q", None),
                    "exact", None, 0.01)
    sem = cs.Served(hit.query, hit.source, "semantic", 0.97, 1.0)
    miss = cs.Served(hit.query, None, None, None, 1.0)
    assert cs.e2e(hit, row) == 0.01
    assert cs.e2e(sem, row) == 301.0
    assert cs.e2e(miss, row) == 905.0


# ---- 판정 규칙

def cand(name, upper=0.0, usd=1.0, p95=100.0, vw=None, rate=None):
    return Candidate(name, upper, usd, p95, 1.0, 100.0, vw, rate)


def test_rules_need_all_conditions():
    assert checks(cand("a")) == {"①": True, "②": True, "③": True}
    assert not all(checks(cand("a", upper=-0.01)).values())
    assert not all(checks(cand("a", usd=1.01)).values())
    assert not all(checks(cand("a", p95=100.1)).values())
    assert checks(cand("c", vw=1, rate=0.0))["④"] is False
    assert checks(cand("c", vw=0, rate=0.011))["④"] is False
    assert checks(cand("c", vw=0, rate=0.01))["④"] is True


def test_choose_cheapest_passing_or_baseline():
    assert choose([cand("a", upper=-0.1)]) == BASELINE
    picks = [cand("a", usd=0.9), cand("b", usd=0.5),
             cand("c", usd=0.1, vw=2, rate=0.0)]
    assert choose(picks) == "b"


# ---- 공급자

def test_openai_schema_is_strict_same_shape():
    config = gen_config("json", "openai")
    fmt = config["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    schema = fmt["schema"]
    assert schema["additionalProperties"] is False
    item = schema["properties"]["sentences"]["items"]
    assert item["additionalProperties"] is False
    assert config["store"] is False
    assert config["reasoning"] == {"effort": "low"}


HIT = Hit(Chunk("v1.36/x", 0, 20, "사이드카 컨테이너도 리사이즈된다"), 0.9)
TITLES = {"v1.36/x": "x"}


def test_answer_with_citations_accepts_provider_config():
    llm = FakeLLM(gen_config("json", "ollama"))
    llm.provider = "ollama"
    llm.reply = json.dumps({"sentences": [
        {"text": "사이드카 컨테이너도 리사이즈된다", "citations": [1]}],
        "refused": False}, ensure_ascii=False)
    live = UncachedLLM(llm, CostLog())  # attempt 인자를 받는 껍질
    answer = answer_with_citations(live, "json", Q, [HIT], TITLES)
    assert not answer.refused and answer.citations() == [1]


def test_answer_with_citations_rejects_other_provider_config():
    llm = FakeLLM(gen_config("json"))  # Gemini 설정인데
    llm.provider = "ollama"  # 공급자는 Ollama
    with pytest.raises(ValueError):
        answer_with_citations(llm, "json", Q, [HIT], TITLES)


def test_ollama_generate_body_and_reply(monkeypatch):
    sent = {}

    def fake_post(self, path, body):
        sent.update(body, path=path)
        return {"message": {"content": "{}"}, "done_reason": "stop",
                "prompt_eval_count": 1112, "eval_count": 135,
                "model": "qwen3.5:2b"}

    monkeypatch.setattr(OllamaLLM, "_post", fake_post)
    llm = OllamaLLM("qwen3.5:2b", gen_config=gen_config("json", "ollama"))
    g = llm.generate("질문", system="시스템")
    assert sent["path"] == "/api/chat" and sent["stream"] is False
    assert sent["think"] is False and sent["options"]["num_ctx"] == 8192
    assert sent["messages"][0] == {"role": "system", "content": "시스템"}
    assert g.finish_reason == "STOP"
    assert (g.usage.input_tokens, g.usage.output_tokens) == (1112, 135)


def test_ollama_down_gives_hint():
    llm = OllamaLLM("qwen3.5:2b", url="http://127.0.0.1:9", timeout=2)
    with pytest.raises(OllamaError) as e:
        llm.generate("질문")
    assert "ollama serve" in str(e.value)
    assert "ollama pull qwen3.5:2b" in str(e.value)


def test_ollama_price_is_zero():
    assert load_prices()["qwen3.5:2b"] == {"input": 0.0, "output": 0.0}
