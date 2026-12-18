"""6장 judge.py: 채점 프롬프트, JSON 읽기, 다시 묻기, 버전·해시,
두 번째 채점자(GptLLM)."""

import json
from types import SimpleNamespace

import pytest

from ragkit.cache import CachedLLM
from ragkit.eval.evalset import EvalItem
from ragkit.config import MissingApiKeyError
from ragkit.eval.judge import (
    RUBRIC, SYSTEM, Example, GptError, GptLLM, Judge, calibrated,
)

from conftest import FakeLLM


def item(kind="사실"):
    return EvalItem("q01", "연차 신청은 언제까지?", "3영업일 전까지",
                    [], True, {"type": kind})


def judge_with(tmp_path, *replies) -> tuple[Judge, FakeLLM]:
    """replies를 차례로 돌려주는 가짜 채점 모델."""
    fake = FakeLLM()
    answers = iter(replies)

    def generate(prompt, *, system=None):
        fake.prompts.append(prompt)
        fake.reply = next(answers)
        return FakeLLM.generate(fake, prompt, system=system)

    fake.prompts = []
    fake.generate = generate
    return Judge(CachedLLM(fake, tmp_path / "judge.jsonl")), fake


def test_correctness_reads_reason_and_verdict(tmp_path):
    reply = json.dumps({"reason": "기한이 같다", "verdict": "맞음"})
    judge, fake = judge_with(tmp_path, reply)
    v = judge.correctness(item(), "3영업일 전까지 신청합니다.")
    assert (v.label, v.reason) == ("맞음", "기한이 같다")
    prompt = fake.prompts[0]
    assert "[기대 답]\n3영업일 전까지" in prompt
    assert "부분 정답은 틀림" in prompt and "개정 충돌:" not in prompt


def test_revised_items_get_a_note(tmp_path):
    reply = json.dumps({"reason": "옛 값", "verdict": "틀림"})
    judge, fake = judge_with(tmp_path, reply)
    judge.correctness(item("개정 충돌"), "5일까지입니다.")
    assert "[문항 종류] 개정 충돌" in fake.prompts[0]


def test_broken_json_asks_once_more_then_gives_up(tmp_path):
    good = json.dumps({"reason": "r", "verdict": "틀림"})
    judge, fake = judge_with(tmp_path, "{깨짐", good)
    assert judge.correctness(item(), "답").label == "틀림"
    assert fake.generate_calls == 2 and judge.failures == 0
    judge, _ = judge_with(tmp_path / "b", "{", '{"verdict": "부분"}')
    v = judge.correctness(item(), "답")
    assert v.label == "" and judge.failures == 1


def test_faithfulness_splits_then_checks(tmp_path):
    claims = json.dumps({"claims": ["신청은 3영업일 전", "팀장 승인"]})
    checks = json.dumps({"checks": [
        {"n": 1, "reason": "조각에 있음", "supported": True},
        {"n": 2, "reason": "없음", "supported": False}]})
    judge, fake = judge_with(tmp_path, claims, checks)
    found = judge.faithfulness("q", "답 [1]", ["[1] reg-01 …"])
    assert [(c.text, c.supported) for c in found] == [
        ("신청은 3영업일 전", True), ("팀장 승인", False)]
    assert "1. 신청은 3영업일 전\n2. 팀장 승인" in fake.prompts[1]


def test_missing_check_numbers_count_as_unsupported(tmp_path):
    checks = json.dumps({"checks": [{"n": 2, "reason": "r",
                                     "supported": True}]})
    judge, _ = judge_with(tmp_path, checks)
    found = judge.citations([("문장1", "[1] …"), ("문장2", "[2] …")])
    assert [c.supported for c in found] == [False, True]
    assert found[0].reason == "답 없음"


def test_empty_inputs_do_not_call_the_model(tmp_path):
    judge, fake = judge_with(tmp_path)
    assert judge.support([], ["x"]) == [] and judge.citations([]) == []
    assert fake.generate_calls == 0


def test_hash_changes_with_examples_and_version(tmp_path):
    judge, _ = judge_with(tmp_path)
    e = Example("q", "기대", "답", "틀림", "결론 없음")
    v2 = calibrated(judge, (e,), ())
    assert v2.version == "judge-v2" and judge.version == "judge-v1"
    assert v2.prompt_hash() != judge.prompt_hash()
    assert len(judge.prompt_hash()) == 12


def test_calibrated_prompt_shows_examples(tmp_path):
    reply = json.dumps({"reason": "r", "verdict": "맞음"})
    judge, fake = judge_with(tmp_path, reply, reply)
    e = Example("반차?", "안 된다", "됩니다", "틀림", "결론이 반대")
    calibrated(judge, (e,), ()).correctness(item(), "답")
    assert "[채점 예시]" in fake.prompts[0]
    assert "판정: 틀림 (이유: 결론이 반대)" in fake.prompts[0]
    no_reason = Example("반차?", "안 된다", "안 됩니다", "맞음", "")
    calibrated(judge, (no_reason,), ()).correctness(item(), "답")
    assert "판정: 맞음\n" in fake.prompts[1]  # 이유가 없으면 판정만


class FakeResponses:
    """OpenAI 클라이언트의 responses.create를 흉내 낸다."""

    def __init__(self, text, status="completed"):
        self.text, self.status, self.calls = text, status, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=30, output_tokens=12)
        return SimpleNamespace(
            output_text=self.text, usage=usage, status=self.status,
            incomplete_details=SimpleNamespace(reason="max_output_tokens"),
            model="gpt-6.2-sol")


def gpt_with(text, status="completed"):
    responses = FakeResponses(text, status)
    client = SimpleNamespace(responses=responses)
    config = {"reasoning": {"effort": "low"}}
    return GptLLM(client=client, gen_config=config), responses


def test_gpt_sends_same_prompt_as_developer_and_user():
    llm, responses = gpt_with('{"verdict": "맞음", "reason": "r"}')
    result = llm.generate("채점할 글", system=SYSTEM)
    sent = responses.calls[0]
    assert sent["model"] == "gpt-6.2-sol"
    assert sent["reasoning"] == {"effort": "low"}
    assert sent["input"] == [
        {"role": "developer", "content": SYSTEM},
        {"role": "user", "content": "채점할 글"}]
    assert result.finish_reason == "STOP"  # completed → STOP
    assert result.usage.input_tokens == 30
    assert result.model_version == "gpt-6.2-sol"


def test_gpt_judge_reads_same_json_and_caches(tmp_path):
    reply = json.dumps({"reason": "기대 답과 같음", "verdict": "맞음"})
    llm, responses = gpt_with(reply)
    judge = Judge(CachedLLM(llm, tmp_path / "gpt.jsonl"))
    assert judge.correctness(item(), "3영업일 전").label == "맞음"
    again = Judge(CachedLLM(llm, tmp_path / "gpt.jsonl"))
    assert again.correctness(item(), "3영업일 전").label == "맞음"
    assert len(responses.calls) == 1  # 두 번째는 캐시에서
    record = json.loads((tmp_path / "gpt.jsonl").read_text("utf-8"))
    assert record["model"] == "gpt-6.2-sol"


def test_gpt_incomplete_answer_is_not_cached(tmp_path):
    llm, _ = gpt_with('{"verdict": "맞', status="incomplete")
    assert llm.generate("p").finish_reason == "max_output_tokens"
    Judge(CachedLLM(llm, tmp_path / "gpt.jsonl")).correctness(item(), "답")
    assert not (tmp_path / "gpt.jsonl").exists()


def test_gpt_without_key_says_how(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    pytest.importorskip("openai")  # 선택 그룹 gpt를 깔았을 때만
    with pytest.raises(MissingApiKeyError, match="OPENAI_API_KEY"):
        GptLLM().generate("p")


def test_rubric_is_four_lines():
    assert len(RUBRIC) == 4


def test_gpt_api_error_becomes_short_message():
    class Denied(Exception):
        status_code, message = 401, "Incorrect API key provided"

    class Responses:
        def create(self, **kwargs):
            raise Denied()

    llm = GptLLM(client=SimpleNamespace(responses=Responses()))
    with pytest.raises(GptError, match="OpenAI API 오류 401"):
        llm.generate("p")
