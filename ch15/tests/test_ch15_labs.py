"""15장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요).

다섯 칸(긴 문맥 ch15-long-*, 에이전트 ch15-agent·ch15-embed, 14장 칸은
14장 캐시), 판정(ch15-judge), 위치 실험(ch15-position), 실행 기록.
"""

import json

import pytest

from ragkit.labs import (
    agent_fail, agent_steps, ch15_runs, ch15_verdict, position,
)

from test_ch04_labs import ROOT, SKIP, copy_project, run


@pytest.fixture
def project(monkeypatch, tmp_path):
    """4장 project와 같되 14·15장 법령·캐시까지 옮긴다."""
    copy_project(ROOT, tmp_path, ignore=SKIP)
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def test_runs_replay_records(project, capsys, monkeypatch):
    out = run(ch15_runs, capsys, monkeypatch)
    assert "새 칸 3개 × 3바퀴 = 693줄" in out
    assert "[긴 문맥] 조문 223개" in out
    for name in ("긴 문맥", "기본 RAG", "그래프 1홉", "에이전트",
                 "에이전트 + 그래프"):
        assert f"| {name} | " in out
    assert "API 0회" in out


def test_verdict_replays(project, capsys, monkeypatch):
    out = run(ch15_verdict, capsys, monkeypatch)
    assert "→ 4부 기본: " in out
    assert "14장 판정 옮겨 적음(못 넘음) |" in out
    assert "※다름" not in out
    assert "| l061 |" in out and "| a015 |" in out
    assert "다중 홉 비중 28/77 = 36%" in out
    assert "API 0회" in out


def position_done() -> bool:
    path = ROOT / "cache/ch15-position-plan.json"
    return path.exists() and json.loads(path.read_text("utf-8")).get(
        "done", False)


@pytest.mark.skipif(not position_done(),
                    reason="위치 실험이 끝까지 돌지 않았다(NOT_RUN.md)")
def test_position_replays_plan(project, capsys, monkeypatch):
    plan = json.loads((project / "cache/ch15-position-plan.json")
                      .read_text("utf-8"))
    out = run(position, capsys, monkeypatch)
    assert f"단일 홉 {plan['items']}문항 × 위치 3칸" in out
    for where in ("맨 앞", "가운데", "맨 끝", "원래 자리"):
        assert f"| {where} | " in out
    assert "API 0회" in out


def test_agent_steps_and_fail(project, capsys, monkeypatch):
    out = run(agent_steps, capsys, monkeypatch)
    assert "[에이전트] 77문항" in out
    assert "[에이전트 + 그래프] 77문항" in out
    out = run(agent_steps, capsys, monkeypatch, "--id", "l061")
    assert "[l061 · 에이전트]" in out and "인용 조문:" in out
    out = run(agent_fail, capsys, monkeypatch)
    assert "[고른 문항]" in out
    assert "API 0회" in out


def test_no_question_text_in_latency_record():
    rows = (ROOT / "cache/ch15-latency.jsonl").read_text("utf-8")
    assert '"question"' not in rows
    assert all(len(json.loads(r)["q_sha"]) == 16
               for r in rows.splitlines())
