"""5장 단계 파일(_steps/)이 그 시점의 완성 코드로 도는지 확인한다.

단계 파일은 본문이 인용한다. 같은 질문이면 완성본과 같은 답·검사
결과가 나와야 한다(캐시 재생, 키 불필요).
"""

import importlib.util
from pathlib import Path

import pytest

from ragkit import generate
from ragkit.labs.answer_runs import answer_llm, prepare

from test_ch04_labs import project  # noqa: F401 (fixture 재사용)

STEPS = Path(__file__).parents[1] / "_steps"


def load_step(name: str):
    path = STEPS / name / "src/ragkit/generate.py"
    if not path.exists():  # 독자 저장소에는 _steps/가 없다
        pytest.skip(f"단계 파일이 없음: _steps/{name}")
    spec = importlib.util.spec_from_file_location(f"step_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("step, variants", [
    ("02-text", ("instruct", "example")),
    ("04-json", generate.PROMPTS),
    ("06-overlap", generate.PROMPTS),
])
def test_step_matches_final(project, step, variants):
    """다시 받은 문항 빼고 같은 답. 04는 네 번째 검사 전이라 다르다."""
    module = load_step(step)
    assert module.PROMPTS == variants
    setup = prepare()
    titles = setup.titles()
    differ = []
    for variant in variants:
        llm = answer_llm(variant, setup.costs)
        for item in setup.items:
            hits = setup.hits(item)
            old = module.answer_with_citations(
                llm, variant, item.question, hits, titles)
            new = generate.answer_with_citations(
                llm, variant, item.question, hits, titles)
            if (old.text(), old.problems) != (new.text(), new.problems):
                differ.append((variant, item.id))
    assert setup.costs.summary()["api_calls"] == 0
    caught = [("json", "c061"), ("json-first", "q04"),
              ("json-first", "c068")]  # 깨진 글을 잡아 다시 받은 셋
    assert differ == (caught if step == "04-json" else [])
