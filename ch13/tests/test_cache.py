import gzip
import json

from conftest import FakeLLM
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
                           "usage", "created_at", "finish_reason",
                           "model_version"}
    assert record["finish_reason"] == "STOP"
    assert len(record["input"]) == 60  # 입력 요약
    assert record["usage"] == {"input_tokens": 10, "output_tokens": 20}


def test_embed_cache_by_task(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    llm.embed(["휴가"], task="query")
    llm.embed(["휴가"], task="query")
    llm.embed(["휴가"], task="document")
    assert fake_llm.embed_calls == 2
    assert llm.embed(["휴가"]).vectors == [[2.0, 1.0, 0.0]]


def test_empty_answer_is_not_cached(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    fake_llm.reply = "  "
    llm.generate("연차는?")
    llm.generate("연차는?")
    assert fake_llm.generate_calls == 2  # 저장하지 않아 다시 부름
    assert not (tmp_path / "c.jsonl").exists()


def test_cut_answer_is_not_cached(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    fake_llm.finish_reason = "MAX_TOKENS"
    result = llm.generate("연차는?")
    assert result.finish_reason == "MAX_TOKENS"
    llm.generate("연차는?")
    assert fake_llm.generate_calls == 2


def test_generation_config_is_part_of_key(tmp_path):
    path = tmp_path / "c.jsonl"
    CachedLLM(FakeLLM(), path).generate("연차는?")
    low = FakeLLM(gen_config={"thinking_config": {"thinking_level": "low"}})
    CachedLLM(low, path).generate("연차는?")
    assert low.generate_calls == 1  # 설정이 달라 캐시가 안 맞음


def test_embed_dim_is_part_of_key(tmp_path):
    path = tmp_path / "c.jsonl"
    CachedLLM(FakeLLM(embed_dim=3072), path).embed(["휴가"])
    small = FakeLLM(embed_dim=768)
    CachedLLM(small, path).embed(["휴가"])
    assert small.embed_calls == 1


def test_embed_key_uses_final_prefixed_text(tmp_path, fake_llm):
    path = tmp_path / "c.jsonl"
    CachedLLM(fake_llm, path).embed(["휴가"])

    class TitledLLM(FakeLLM):
        def embed_text(self, text, task):
            return f"title: 연차휴가 규정 | text: {text}"

    titled = TitledLLM()
    CachedLLM(titled, path).embed(["휴가"])
    assert titled.embed_calls == 1  # 접두어가 바뀌면 새 요청


def test_gz_cache_is_gzip_jsonl(tmp_path, fake_llm):
    path = tmp_path / "c.jsonl.gz"
    CachedLLM(fake_llm, path, compact=True).embed(["휴가"])
    CachedLLM(fake_llm, path, compact=True).embed(["연차"])
    with gzip.open(path, "rt", encoding="utf-8") as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2  # 덧붙여도 줄 단위 그대로 읽힌다
    again = CachedLLM(fake_llm, path, compact=True)
    again.embed(["휴가"])
    assert fake_llm.embed_calls == 2
