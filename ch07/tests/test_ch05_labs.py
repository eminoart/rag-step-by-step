"""5장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요)."""

import json

import pytest

from ragkit.labs import (
    cite, cite_fail, conclusion, invented, prompts, threshold,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)


def test_prompts_table(project, capsys, monkeypatch):
    out = run(prompts, capsys, monkeypatch)
    assert ("| v0(2장 프롬프트) | - | - | - | 8/10 | 0/50 | 38/40 |"
            in out)
    assert "| ① 지시만 | 60/60 | 0 | 0 | 10/10 | 1/50 | 36/40 |" in out
    assert "| ③ 구조화 출력 | 59/60 | 1 | 0 | 10/10 | 0/50 | 37/40 |" in out
    assert ("| ④ 구조화+결론 먼저 | 58/60 | 2 | 0 | 9/10 | 0/50 | 37/40 |"
            in out)
    assert "API 0회" in out


def test_prompts_saves_answer_runs(project, capsys, monkeypatch):
    run(prompts, capsys, monkeypatch)
    path, = (project / "runs/policy-v1").glob("*-ch05-json.json")
    saved = json.loads(path.read_text("utf-8"))
    assert len(saved["rows"]) == 50 and len(saved["answers"]) == 60
    assert saved["config"]["prompt"] == "json"
    q06 = next(a for a in saved["answers"] if a["id"] == "q06")
    assert q06["citations"] == [1] and q06["stage"] is None
    assert q06["chunks"][0]["doc_id"] == "ntc-01"
    assert q06["fact_label"] == "맞음" and q06["retries"] == 0


def test_threshold_three_columns(project, capsys, monkeypatch):
    out = run(threshold, capsys, monkeypatch)
    assert "| 0.690 | 8/10 | 5/50 | 통과 ← 고른 값 |" in out
    assert "| 0.695 | 8/10 | 11/50 | 넘음 |" in out
    assert ("| ③ 구조화 출력 | 8/10 · 5/50 | 10/10 · 0/50 | "
            "10/10 · 5/50 (점수 8·LLM 2) |") in out
    assert ("| ④ 구조화+결론 먼저 | 8/10 · 5/50 | 9/10 · 0/50 | "
            "10/10 · 5/50 (점수 8·LLM 2) |") in out
    assert "[1부 최종] ③ 구조화 출력, LLM만" in out
    assert "답 없음 거절: v0 8/10 → 10/10, +0.20 [+0.00, +0.50]" in out
    assert "API 0회" in out


def test_conclusion_first(project, capsys, monkeypatch):
    out = run(conclusion, capsys, monkeypatch)
    assert ("④ 구조화+결론 먼저  틀림     첫 문장 결론 예   | 내일 반차를 "
            "쓰는 것은 가능합니다.") in out
    assert "[판정이 바뀐 문항] ③ 구조화 출력 → ④ 구조화+결론 먼저: 3개" in out
    assert "  q06 결론 어긋남 → 맞음" in out
    assert "사실표 맞음 37/40 → 37/40" in out


def test_cite_fail(project, capsys, monkeypatch):
    out = run(cite_fail, capsys, monkeypatch)
    assert "[① 네 번째 검사가 잡은 답] 3개(검사 셋은 통과)" in out
    assert "      읽은 글: ㅃㅂㅁ" in out
    assert "\\u3143\\u3142\\u3141" in out  # 받은 JSON 그대로
    assert out.count("검사: 1번 문장 인용 청크와 겹침 0%") == 3
    assert "    다시 받은 답: 내일 반차를 쓰는 것은 가능합니다. [1][2]" in out
    assert "      검사: 문제 없음, 판정 맞음" in out
    assert "    답 첫 문장: 아니요, 다 넘어가지 않습니다. [1][2]" in out
    assert "[2] reg-01 400–761 안 근거: 그해 쓰지 못한 연차는" in out


def test_invented(project, capsys, monkeypatch):
    out = run(invented, capsys, monkeypatch)
    assert "[v0 답 없음 10문항] 거절 8, 답함 2" in out
    assert "[답함] c110" in out
    assert "문서 어디에도 없는 숫자: 없음" in out


@pytest.mark.parametrize("args, expect", [
    (["올해 연차 8개 남았는데 내년으로 다 넘어가요?"],
     "  1. 아니요, 다 넘어가지 않습니다.  [1][2]"),
    (["올해 연차 8개 남았는데 내년으로 다 넘어가요?", "--prompt",
      "json-first"], "  2. 따라서 8개는 모두 이월할 수 있습니다.  [1]"),
    (["내일 반차 써도 돼요?", "--prompt", "json-first"],
     "[첫 시도(검사 실패)]\n{\"sentences\": [{\"text\": \"\\u3143"),
    (["회사에서 주차 지원 돼요?", "--prompt", "json", "--threshold",
      "0.69"], "[거절] 예, 점수 거절(검색 점수)"),
])
def test_cite_one_question(project, capsys, monkeypatch, args, expect):
    out = run(cite, capsys, monkeypatch, *args)
    assert expect in out
    assert "API 0회" in out


def test_threshold_afterwards_equals_threshold_inside(project):
    """점수 거절을 나중에 겹친 계산(with_threshold) = generate.py 안의 점수 거절."""
    from ragkit.labs.answer_runs import prepare, run_variant, with_threshold

    setup = prepare()
    inside = run_variant(setup, "json", threshold=0.69)
    after = with_threshold(setup, run_variant(setup, "json"), 0.69)
    assert [(r.text, r.refused, r.stage, r.label) for r in inside] == [
        (r.text, r.refused, r.stage, r.label) for r in after]
    assert sum(r.stage == "score" for r in inside) == 13  # 8 + 5
