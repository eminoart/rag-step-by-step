import json

from ragkit.cache import CachedLLM, request_key


def test_same_request_same_key():
    a = request_key({"prompt": "안녕", "model": "m"})
    b = request_key({"model": "m", "prompt": "안녕"})
    assert a == b
    assert a != request_key({"model": "m", "prompt": "안녕?"})


def test_second_generate_comes_from_cache(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    first = llm.generate("연차는?")
    second = llm.generate("연차는?")
    assert fake_llm.generate_calls == 1
    assert first.text == second.text
    assert [e.cached for e in llm.costs.entries] == [False, True]


def test_attempt_makes_a_new_request(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    answers = {llm.generate("연차는?", attempt=i).text for i in range(3)}
    assert fake_llm.generate_calls == 3
    assert len(answers) == 3


def test_system_prompt_is_part_of_key(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    llm.generate("연차는?", system="짧게")
    llm.generate("연차는?", system="길게")
    assert fake_llm.generate_calls == 2


def test_cache_survives_restart(tmp_path, fake_llm):
    path = tmp_path / "c.jsonl"
    CachedLLM(fake_llm, path).generate("연차는?")
    again = CachedLLM(fake_llm, path).generate("연차는?")
    assert fake_llm.generate_calls == 1
    assert again.usage.input_tokens == 10


def test_record_fields(tmp_path, fake_llm):
    path = tmp_path / "c.jsonl"
    CachedLLM(fake_llm, path).generate("가" * 100)
    record = json.loads(path.read_text("utf-8"))
    assert set(record) == {"key", "kind", "model", "input", "output",
                           "usage", "created_at"}
    assert len(record["input"]) == 60  # 입력 요약
    assert record["usage"] == {"input_tokens": 10, "output_tokens": 20}


def test_embed_cache_by_task(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    llm.embed(["휴가"], task="query")
    llm.embed(["휴가"], task="query")
    llm.embed(["휴가"], task="document")
    assert fake_llm.embed_calls == 2
    assert llm.embed(["휴가"]).vectors == [[2.0, 1.0, 0.0]]
