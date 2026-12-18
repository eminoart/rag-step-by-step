"""실제 Gemini 호출. 키가 있을 때만 돈다: uv run pytest -m live"""

import pytest

from ragkit.config import has_api_key
from ragkit.llm import GeminiLLM

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not has_api_key(), reason="GEMINI_API_KEY 없음"),
]


def test_generate_returns_text_and_tokens():
    result = GeminiLLM().generate("1+1은? 숫자만 답하세요.")
    assert result.text.strip()
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0
    assert result.finish_reason == "STOP"
    assert result.model_version  # 응답이 알려 준 모델 이름


def test_embed_returns_one_vector_per_text():
    result = GeminiLLM().embed(["연차", "출장비"])
    assert len(result.vectors) == 2
    assert len(result.vectors[0]) == 3072  # 기본 차원


def test_count_tokens_is_positive():
    assert GeminiLLM().count_tokens("연차는 반차 단위로 쓸 수 있습니다.") > 0


def test_embed_smaller_dimension():
    result = GeminiLLM(embed_dim=768).embed(["연차"])
    assert len(result.vectors[0]) == 768


def test_v0_search_finds_leave_rule():
    from pathlib import Path

    from ragkit.pipeline import (
        PipelineConfig, embed_chunks, read_docs, search, split_chunks,
    )

    folder = Path(__file__).parents[1] / "data" / "policy"
    docs = [d for d in read_docs(folder) if d.id in {"reg-01", "reg-05"}]
    chunks = split_chunks(docs, PipelineConfig())
    llm = GeminiLLM()
    vectors = embed_chunks(llm, chunks)
    hits = search(llm, "연차 신청 기한은?", vectors, chunks, k=1)
    assert hits[0].chunk.doc_id == "reg-01"


def test_vectors_come_normalized():
    # 3,072차원도, 줄인 768차원도 길이 1로 온다(공식 문서, 3장)
    import numpy as np

    for dim in (3072, 768):
        [vector] = GeminiLLM(embed_dim=dim).embed(["연차"]).vectors
        assert np.isclose(np.linalg.norm(vector), 1.0, atol=1e-4)


def test_plain_string_list_merges_into_one():
    # 실패 사례(3장): Content로 감싸지 않으면 벡터가 하나로 합쳐진다
    from ragkit.labs.batch_trap import ListGemini

    assert len(ListGemini().embed(["연차", "출장비", "재택"]).vectors) == 1


def test_synth_returns_json_with_real_quote(monkeypatch):
    """평가 세트 합성(4장): JSON이 오고 인용을 원문에서 찾는다."""
    from pathlib import Path

    from ragkit.eval.synth import SYSTEM, Task, build_prompt, parse
    from ragkit.labs.make_evalset import synth_gemini
    from ragkit.pipeline import read_docs

    monkeypatch.chdir(Path(__file__).parents[1])
    docs = {d.id: d for d in read_docs(Path("data/policy"))}
    task = Task("live", "사실", "real", [("reg-14", docs["reg-14"].text)])
    result = synth_gemini().generate(build_prompt(task, docs), system=SYSTEM)
    assert result.finish_reason == "STOP"
    cand = parse(task, result.text, docs)
    assert cand.problem in (None, "① 인용이 원문에 없음")  # 형식 오류는 아님
    assert cand.question


def test_structured_answer_is_schema_json():
    """근거 달고 답하기(5장): JSON 스키마로 받으면 모양이 맞게 온다."""
    from ragkit.generate import (
        build_prompt, gen_config, read_reply,
    )
    from ragkit.pipeline import SYSTEM, Chunk, Hit

    hits = [Hit(Chunk("reg-01", 0, 30, "연차는 3영업일 전까지 신청한다."),
                0.8)]
    prompt = build_prompt("json", "연차 신청 기한은?", hits,
                          {"reg-01": "연차휴가 규정"})
    llm = GeminiLLM(gen_config=gen_config("json"))
    result = llm.generate(prompt, system=SYSTEM)
    assert result.finish_reason == "STOP"
    sentences, refused, problems = read_reply("json", result.text, hits)
    assert "JSON 깨짐" not in problems  # 겹침 검사는 드물게 걸릴 수 있음
    assert isinstance(refused, bool)


def test_judge_returns_verdict_json(tmp_path):
    """채점기(6장): 채점 모델이 reason·verdict JSON을 돌려준다."""
    from ragkit.cache import CachedLLM
    from ragkit.cost import CostLog
    from ragkit.eval.evalset import EvalItem
    from ragkit.eval.judge import Judge
    from ragkit.labs.grading import judge_llm

    llm = judge_llm(CostLog())
    judge = Judge(CachedLLM(llm.llm, tmp_path / "judge.jsonl"))
    item = EvalItem("t1", "연차 신청 기한은?", "3영업일 전까지", [], True,
                    {"type": "사실"})
    verdict = judge.correctness(item, "연차는 3영업일 전까지 신청합니다.")
    assert verdict.label in ("맞음", "틀림") and verdict.reason
    assert judge.failures == 0
