"""실제 OpenAI 호출(6장 두 번째 채점자). 키와 gpt 그룹이 있을 때만:
uv sync --group gpt → uv run pytest -m live_gpt"""

import importlib.util
import json

import pytest

from ragkit.config import has_openai_key
from ragkit.cost import CostLog
from ragkit.eval.judge import SYSTEM
from ragkit.labs.grading import gpt_llm

pytestmark = [
    pytest.mark.live_gpt,
    pytest.mark.skipif(importlib.util.find_spec("openai") is None,
                       reason="openai 없음(uv sync --group gpt)"),
    pytest.mark.skipif(not has_openai_key(), reason="OPENAI_API_KEY 없음"),
]


def test_gpt_judge_answers_json():
    llm = gpt_llm(CostLog()).llm  # 캐시 없이 바로 부른다
    prompt = ('1+1은 2인가요? 형식: {"reason": "…", "verdict": "맞음"}')
    result = llm.generate(prompt, system=SYSTEM)
    assert result.finish_reason == "STOP"
    assert json.loads(result.text)["verdict"] in ("맞음", "틀림")
    assert result.usage.input_tokens > 0
