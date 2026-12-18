"""6장 단계 파일(_steps/)이 그 시점의 완성 코드로 도는지 확인한다.
01·02는 judge.py, 07은 eval/agreement.py(퇴화 표시 전), 08·09는
labs/agreement.py(GPT를 붙인 보정 전, 보정 뒤 κ만으로 판단한 시점).

같은 답이면 단계 파일의 채점기도 완성본과 같은 프롬프트를 보내므로
캐시에서 같은 판정이 나와야 한다(키 불필요).
"""

import importlib.util
from pathlib import Path

import pytest

from ragkit.labs import agreement
from ragkit.labs.answer_runs import prepare
from ragkit.labs.grading import (
    FINAL, block, cited, grade_row, judge_llm, make_judge, run_variant,
)

from test_ch04_labs import project  # noqa: F401 (fixture 재사용)

STEPS = Path(__file__).parents[1] / "_steps"


def load_step(name: str, file: str = "eval/judge.py"):
    path = STEPS / name / "src/ragkit" / file
    if not path.exists():  # 독자 저장소에는 _steps/가 없다
        pytest.skip(f"단계 파일이 없음: _steps/{name}")
    stem = file.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(f"{stem}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def answered(setup):
    return [r for r in run_variant(setup, FINAL)
            if r.item.answerable and not r.refused]


def test_step01_correctness_matches_final(project):
    setup = prepare()
    step = load_step("01-correct").Judge(judge_llm(setup.costs))
    final = make_judge(setup)
    for row in answered(setup):
        mine = step.correctness(row.item, row.text)
        theirs = final.correctness(row.item, row.text)
        assert (mine.label, mine.reason) == (theirs.label, theirs.reason)
    assert setup.costs.summary()["api_calls"] == 0


def test_step02_faithfulness_matches_final(project):
    setup = prepare()
    step = load_step("02-faith").Judge(judge_llm(setup.costs))
    judge = make_judge(setup)
    titles = setup.titles()
    for row in answered(setup):
        chunks = [block(n, h, titles) for n, h in cited(setup, row)]
        mine = step.faithfulness(row.item.question, row.text, chunks)
        grade = grade_row(judge, setup, row)
        assert ([(c.text, c.supported) for c in mine]
                == [(c.text, c.supported) for c in grade.claims])
    assert setup.costs.summary()["api_calls"] == 0


def test_step08_agreement_matches_final_before_calibration(
        project, capsys, monkeypatch):
    """8단계(보정 전) 일치도가 완성본의 ①·② 줄과 같다."""
    step = load_step("08-gpt", "labs/agreement.py")
    monkeypatch.setattr("sys.argv", ["agreement"])
    step.main()
    mine = capsys.readouterr().out
    agreement.main()
    final = capsys.readouterr().out
    head = final.split("[③ 보정]")[0]
    assert mine.split("[④ 판단]")[0] == head
    assert "[④ 판단] 보정 전 확인용 20건" in mine
    assert "API 0회" in mine


def test_step07_agreement_numbers_match_final():
    """7단계 eval/agreement.py는 퇴화 표시(only)만 없고 숫자는 같다."""
    from ragkit.eval import agreement as final
    step = load_step("07-kappa", "eval/agreement.py")
    a = ["맞음"] * 7 + ["틀림"] * 3
    b = ["맞음"] * 6 + ["틀림"] * 4
    mine, theirs = step.compare(a, b), final.compare(a, b)
    assert (mine.n, mine.rate, mine.kappa) == (
        theirs.n, theirs.rate, theirs.kappa)
    assert not hasattr(mine, "only")


def test_step09_agreement_matches_final_before_rule(
        project, capsys, monkeypatch):
    """9단계(보정 뒤, κ만)는 완성본과 [④ 판단] 앞까지 같고 충실도는
    κ 0.00이라 '사람 확인 필요'(10단계에서 판단 보류)."""
    step = load_step("09-calibrate", "labs/agreement.py")
    monkeypatch.setattr("sys.argv", ["agreement"])
    step.main()
    mine = capsys.readouterr().out
    agreement.main()
    final = capsys.readouterr().out
    assert mine.split("[④ 판단]")[0] == final.split("[④ 판단]")[0]
    assert "  충실도: 사람 확인 필요\n" in mine
    assert ("  충실도: 판단 보류(근거 없는 답이 표본에 없음)\n"
            in final)
    assert "API 0회" in mine
