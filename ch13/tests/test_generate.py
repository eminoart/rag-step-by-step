"""5장 generate.py: 번호 붙이기, 답 읽기, 검사 넷, 점수 거절과 LLM 거절, 재시도."""

import json

import pytest

from ragkit.cache import CachedLLM
from ragkit.generate import (
    ANSWER_SCHEMA, REFUSAL, Sentence, answer_with_citations, build_prompt,
    citation_problems, gen_config, overlap, overlap_problems, parse_json,
    parse_text, read_reply,
)
from ragkit.pipeline import Chunk, Hit

TITLES = {"reg-01": "연차휴가 규정", "ntc-01": "연차 이월 공지"}


def hits(*scores):
    docs = ["reg-01", "ntc-01"]
    return [Hit(Chunk(docs[n % 2], 0, 4, f"청크{n + 1}"), s)
            for n, s in enumerate(scores)]


FIVE = hits(0.9, 0.8, 0.7, 0.6, 0.5)  # 번호 [1]~[5]


def test_prompt_numbers_chunks_with_doc_and_title():
    prompt = build_prompt("instruct", "연차?", hits(0.8, 0.7), TITLES)
    assert "[1] reg-01 연차휴가 규정\n청크1" in prompt
    assert "[2] ntc-01 연차 이월 공지\n청크2" in prompt
    assert REFUSAL in prompt and prompt.endswith("[질문]\n연차?")


def test_prompt_variants_differ_only_in_rules():
    h = hits(0.8)
    one, two = (build_prompt(v, "q", h, TITLES)
                for v in ("instruct", "example"))
    assert "[예시]" in two and "[예시]" not in one
    first = build_prompt("json-first", "q", h, TITLES)
    assert "결론" in first and "결론" not in build_prompt(
        "json", "q", h, TITLES)
    with pytest.raises(ValueError):
        build_prompt("free", "q", h, TITLES)


def test_parse_text_splits_sentences_and_citations():
    raw = "반차는 3영업일 전에 신청합니다 [1]. 급하면 팀장에게 알립니다. [2]"
    sentences, refused = parse_text(raw)
    assert sentences == [Sentence("반차는 3영업일 전에 신청합니다.", (1,)),
                         Sentence("급하면 팀장에게 알립니다.", (2,))]
    assert not refused


def test_parse_text_list_and_bold():
    raw = "**네.** [1]\n- 최대 10일까지 [1][2]\n"
    sentences, _ = parse_text(raw)
    assert [s.citations for s in sentences] == [(1,), (1, 2)]


def test_refusal_sentence_is_exact():
    assert parse_text(REFUSAL) == ([Sentence(REFUSAL, ())], True)
    _, refused, problems = read_reply("instruct", REFUSAL, FIVE)
    assert refused and problems == []
    mixed = f"{REFUSAL} 다만 팀장에게 물어보세요 [1]."
    assert read_reply("instruct", mixed, FIVE)[2] == ["거절 문장과 답이 섞임"]


def test_citation_problems():
    ok = [Sentence("가", (1,)), Sentence("나", (2, 5))]
    assert citation_problems(ok, False, 5) == []
    bad = [Sentence("가", ()), Sentence("나", (6,))]
    assert citation_problems(bad, False, 5) == [
        "1번 문장 인용 없음", "2번 문장 없는 번호 [6]"]
    assert citation_problems([], False, 5) == ["빈 답"]


def test_parse_json_and_broken_json():
    raw = json.dumps({"sentences": [{"text": "가", "citations": [1]}],
                      "refused": False})
    assert parse_json(raw) == ([Sentence("가", (1,))], False)
    assert read_reply("json", '{"sentences": [', FIVE)[2] == ["JSON 깨짐"]
    no_flag = json.dumps({"sentences": []})
    assert read_reply("json", no_flag, FIVE)[2] == ["JSON 깨짐"]
    text_cite = json.dumps({"sentences": [{"text": "가",
                                           "citations": ["1"]}],
                            "refused": False})
    assert read_reply("json", text_cite, FIVE)[2] == ["JSON 깨짐"]


def test_json_refused_ignores_sentences():
    raw = json.dumps({"sentences": [{"text": "모름", "citations": []}],
                      "refused": True})
    assert read_reply("json-first", raw, FIVE) == ([], True, [])


def test_gen_config_sends_schema_only_for_json():
    assert gen_config("instruct") == {} == gen_config("example")
    cfg = gen_config("json-first")
    assert cfg["response_mime_type"] == "application/json"
    assert cfg["response_json_schema"] is ANSWER_SCHEMA
    assert list(ANSWER_SCHEMA["properties"]) == ["sentences", "refused"]


def cached(fake_llm, tmp_path, variant="instruct"):
    fake_llm.gen_config = gen_config(variant)
    return CachedLLM(fake_llm, tmp_path / "c.jsonl")


def test_threshold_refuses_without_calling(fake_llm, tmp_path):
    llm = cached(fake_llm, tmp_path)
    a = answer_with_citations(llm, "instruct", "q", hits(0.60, 0.5),
                              TITLES, threshold=0.65)
    assert a.refused and a.stage == "score" and a.text() == REFUSAL
    assert fake_llm.generate_calls == 0


def test_llm_refusal_is_stage_two(fake_llm, tmp_path):
    llm = cached(fake_llm, tmp_path, "json")
    fake_llm.reply = json.dumps({"sentences": [], "refused": True})
    a = answer_with_citations(llm, "json", "q", hits(0.9), TITLES,
                              threshold=0.65)
    assert (a.refused, a.stage, a.retries) == (True, "llm", 0)
    assert fake_llm.generate_calls == 1


def test_retry_once_then_record_problem(fake_llm, tmp_path):
    llm = cached(fake_llm, tmp_path)
    fake_llm.reply = "근거 없는 문장입니다."
    a = answer_with_citations(llm, "instruct", "q", hits(0.9), TITLES)
    assert fake_llm.generate_calls == 2  # 첫 시도 + 재시도 1회
    assert a.retries == 1 and a.problems == ("1번 문장 인용 없음",)
    assert len(llm.records) == 2  # 재시도는 attempt=1로 따로 캐시
    # 다시 받아도 걸리면 보여 주지 않고 거절로(문제 목록은 남긴다)
    assert (a.refused, a.stage, a.text()) == (True, "check", REFUSAL)
    assert a.sentences == () and a.raw == "근거 없는 문장입니다."


LEAVE = [Hit(Chunk("reg-01", 0, 20, "연차는 3영업일 전에 신청한다."), 0.9),
         Hit(Chunk("ntc-01", 0, 20, "당일 연차는 안 됩니다."), 0.8)]


def test_good_answer_and_text(fake_llm, tmp_path):
    llm = cached(fake_llm, tmp_path, "json")
    fake_llm.reply = json.dumps({"sentences": [
        {"text": "안 됩니다.", "citations": [2]},
        {"text": "3영업일 전에 신청합니다.", "citations": [1, 1, 2]}],
        "refused": False})
    a = answer_with_citations(llm, "json", "q", LEAVE, TITLES)
    assert a.problems == () and a.retries == 0
    assert a.text() == "안 됩니다. [2] 3영업일 전에 신청합니다. [1][2]"
    assert a.citations() == [1, 2]


def test_wrong_gen_config_is_rejected(fake_llm, tmp_path):
    llm = cached(fake_llm, tmp_path, "instruct")
    with pytest.raises(ValueError):
        answer_with_citations(llm, "json", "q", hits(0.9), TITLES)


def test_overlap_counts_two_letter_pairs():
    assert overlap("3영업일 전에 신청", ["연차는 3영업일 전에 신청한다."]) == 1.0
    assert overlap("ㅃㅂㅁ", ["연차는 3영업일 전에 신청한다."]) == 0.0
    garbage = [Sentence("ㅃㅂㅁ", (2,)), Sentence("3영업일 전에 신청", (1,))]
    assert overlap_problems(garbage, LEAVE) == ["1번 문장 인용 청크와 겹침 0%"]


class TwoReplies:
    """첫 시도는 깨진 글, 재시도는 제대로 된 답을 돌려주는 가짜."""

    model, embed_model, embed_dim = "gemini-3.5-flash-lite", "e", 3
    gen_config = gen_config("json")

    def __init__(self, *replies):
        self.replies = list(replies)

    def generate(self, prompt, *, system=None):
        from ragkit.llm import Generation, Usage
        return Generation(self.replies.pop(0), self.model, Usage(1, 1),
                          "STOP")


def test_broken_text_is_caught_and_retried(tmp_path):
    """네 번째 검사(5장 실측: \\u 이스케이프로 깨진 글)."""
    bad = json.dumps({"sentences": [{"text": "\u3143\u3142\u3141",
                                     "citations": [1]}], "refused": False})
    good = json.dumps({"sentences": [{"text": "3영업일 전에 신청합니다.",
                                      "citations": [1]}], "refused": False})
    assert "ㅃㅂㅁ" in json.loads(bad)["sentences"][0]["text"]
    llm = CachedLLM(TwoReplies(bad, good), tmp_path / "c.jsonl")
    a = answer_with_citations(llm, "json", "q", LEAVE, TITLES)
    assert a.retries == 1 and a.problems == () and a.first == bad
    assert a.text() == "3영업일 전에 신청합니다. [1]"
    assert read_reply("json", bad, LEAVE)[2] == [
        "1번 문장 인용 청크와 겹침 0%"]


@pytest.mark.parametrize("variant, reply, problem", [
    ("json", '{"sentences": [', "JSON 깨짐"),
    ("json", json.dumps({"sentences": [{"text": "ㅃㅂㅁ", "citations": [1]}],
                         "refused": False}), "1번 문장 인용 청크와 겹침 0%"),
    ("instruct", "회사는 주차비를 지원합니다 [7].", "1번 문장 없는 번호 [7]"),
])
def test_failed_twice_becomes_refusal(fake_llm, tmp_path, variant, reply,
                                      problem):
    """두 번 다 검사에 걸린 답은 사용자에게 보이지 않는다."""
    llm = cached(fake_llm, tmp_path, variant)
    fake_llm.reply = reply
    a = answer_with_citations(llm, variant, "q", LEAVE, TITLES)
    assert fake_llm.generate_calls == 2
    assert (a.refused, a.stage, a.text()) == (True, "check", REFUSAL)
    assert a.problems == (problem,) and a.first == reply
