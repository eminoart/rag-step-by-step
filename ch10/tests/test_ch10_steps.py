"""10장 단계 중간 파일(_steps/)이 그 시점에 돌아가는지 확인한다."""

import importlib.util
import json
from pathlib import Path

import pytest
from conftest import FakeLLM

from ragkit import query
from ragkit.query import build_prompt, parse_texts

STEP = Path(__file__).parents[1] / \
    "_steps/03-query-plain/src/ragkit/query.py"

pytestmark = pytest.mark.skipif(not STEP.exists(),
                                reason="_steps/가 없는 사본")


def load_step():
    spec = importlib.util.spec_from_file_location("query_step", STEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_uses_same_prompts():
    step = load_step()
    assert (step.REWRITE, step.MULTI, step.HYDE) == \
        (query.REWRITE, query.MULTI, query.HYDE)
    assert step.N_MULTI == query.N_MULTI
    assert "cache" not in STEP.read_text("utf-8").split('"""')[2]


class Recorder(FakeLLM):
    """받은 프롬프트·시스템 지시를 남긴다."""

    def generate(self, prompt, *, system=None):
        self.seen = (prompt, system)
        return super().generate(prompt, system=system)


@pytest.mark.parametrize("kind, reply", [
    ("rewrite", "고친 질문"),
    ("multi", json.dumps({"queries": ["가", "나", "다", "라"]})),
    ("hyde", "가짜 답 한 단락"),
])
def test_step_gives_same_texts_as_final(kind, reply):
    step = load_step()
    llm = Recorder()
    llm.reply = reply
    texts = getattr(step, kind)(llm, "질문")
    assert llm.seen == (build_prompt(kind, "질문"),
                        query.KINDS[kind].system)
    assert texts == parse_texts(kind, reply, "질문")[0]
