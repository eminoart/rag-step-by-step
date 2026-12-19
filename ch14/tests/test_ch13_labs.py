"""13장 실습 명령을 기록·캐시에서 재생해 확인한다.

키·네트워크·Ollama가 필요 없다(트레이스 기록 cache/ch13-latency-*.jsonl,
답 cache/ch12-answers·ch13-answers-*, 채점 ch12-judge·ch13-judge, 질의
임베딩 ch12-embed·ch13-embed). 지연(ms)은 기록 그대로라 숫자도 본다.
캐시 칸의 지연은 이 PC에서 잰 조회 시간이 더해져 칸 이름만 본다.
"""

import json

import pytest

from ragkit.labs import (
    cache_stream, latency, ops_verdict, providers, replay, traced,
)
from ragkit.obs import question_hash

from test_ch04_labs import ROOT, SKIP, copy_project, run


@pytest.fixture
def project(monkeypatch, tmp_path):
    """4장 project와 같되 12·13장 문서·캐시까지 옮긴다."""
    copy_project(ROOT, tmp_path, ignore=SKIP)
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def first_question(project) -> str:
    line = (project / "evalsets/techdocs-v1.jsonl").read_text(
        "utf-8").splitlines()[0]
    return json.loads(line)["question"]


def test_latency_replays_record(project, capsys, monkeypatch):
    out = run(latency, capsys, monkeypatch)
    assert out.startswith("[기록] cache/ch13-latency-gemini.jsonl")
    assert "gemini-3.5-flash-lite, 89문항 × 3바퀴 = 267줄" in out
    assert "| 검색 | 4.1 | 5.9 |" in out
    assert "| 끝에서 끝까지 | 891.5 | 1,171.9 | 100% |" in out
    assert "[상태] 답함 205, 거절 61, 형식 실패 1, 오류 0" in out
    assert "실행일 단가 $0.001121" in out
    assert "가장 비싼 줄 3cbd10b449f3 $0.164623(생성 2번, 출력 " \
        "65,617토큰, 108.6초) = 전체 비용의 55%" in out
    assert "예산 1,000ms 넘음(보고만" in out


def test_latency_other_providers(project, capsys, monkeypatch):
    out = run(latency, capsys, monkeypatch, "--provider", "openai")
    assert "OpenAI, 생성 모델 gpt-6.2-sol, 89문항 × 3바퀴" in out
    out = run(latency, capsys, monkeypatch, "--provider", "ollama")
    assert "Ollama(이 CPU), 생성 모델 qwen3.5:2b, 89문항 × 3바퀴" in out


def test_latency_without_record_says_how(project, capsys, monkeypatch):
    (project / "cache/ch13-latency-gemini.jsonl").unlink()
    with pytest.raises(SystemExit) as e:
        run(latency, capsys, monkeypatch)
    assert "기록이 없습니다" in str(e.value)
    assert "--fresh" in str(e.value)


def test_traced_keeps_hash_unless_asked(project, capsys, monkeypatch):
    q = first_question(project)
    out = run(traced, capsys, monkeypatch, q)
    assert f'"q_sha": "{question_hash(q)}"' in out
    assert "API 0회" in out
    log = (project / "logs/traces.jsonl").read_text("utf-8")
    assert q not in log
    run(traced, capsys, monkeypatch, q, "--keep-text")
    rows = (project / "logs/traces.jsonl").read_text("utf-8").splitlines()
    assert json.loads(rows[-1])["question"] == q


def test_replay_lists_failed_and_slowest(project, capsys, monkeypatch):
    out = run(replay, capsys, monkeypatch, "--list")
    assert "[실패] 267줄 중 1줄(형식 실패·오류)" in out
    assert "  992833b87e32 gemini check" in out
    assert "  3cbd10b449f3 gemini answered 108,636ms" in out


def test_replay_failed_question_from_cache(project, capsys, monkeypatch):
    out = run(replay, capsys, monkeypatch, "992833b87e32")
    assert "[원래] 992833b87e32 gemini check" in out
    assert "(응답 캐시를 거침)" in out
    assert "[질문] etcd 쪽에 헬스체크용" in out
    assert "API 0회" in out


def test_cache_stream_hits_and_wrong_hits(project, capsys, monkeypatch):
    out = run(cache_stream, capsys, monkeypatch)
    assert "[흐름] 질의 묶음 490개 + 버전만 바꾼 짝 150개 = 640개" in out
    assert "버전 지정 문항 23개: k112, k115" in out
    assert "| 정확 + 의미 0.95 | 58.0% | 0 · 371 | 37 | 0 · 9 · 28 | " \
        "5.8% |" in out
    assert "| 정확 + 의미 0.95 + 버전 키 | 55.5% | 0 · 355 | 0 | " \
        "0 · 0 · 0 | 0.0% |" in out
    assert "[실패 사례] 정확 + 의미 0.90 칸, 흐름 201번째 질의(내용 " \
        "틀림, 문항 k165)" in out
    assert "| 정확 + 의미 0.95 + 버전 키 | 0.75 | -0.03 [-0.08, +0.01] | " \
        "$0.000233 / $0.000233 |" in out
    assert "API 0회" in out


def test_providers_table(project, capsys, monkeypatch):
    out = run(providers, capsys, monkeypatch)
    assert "[평가 세트] techdocs-v1: 89문항" in out
    assert "| Gemini(기준선) | gemini-3.5-flash-lite | 0.78 " \
        "[0.68, 0.88] | - |" in out
    assert "| OpenAI | gpt-6.2-sol | 0.85 [0.77, 0.93] | " \
        "+0.07 [-0.01, +0.15] |" in out
    assert "| Ollama(이 CPU) | qwen3.5:2b | 0.42 [0.32, 0.52] | " \
        "-0.36 [-0.48, -0.23] |" in out
    assert "[한계] 다른 회사 답도 judge-v2" in out
    assert "API 0회" in out


def test_ops_verdict_picks_with_frozen_rules(project, capsys,
                                             monkeypatch):
    out = run(ops_verdict, capsys, monkeypatch)
    assert "| OpenAI | +0.15 |" in out
    assert "| Ollama(이 CPU) | -0.23 |" in out
    assert "→ 정확 + 의미 0.95 + 버전 키" in out
    assert "[지연 예산]" in out
    assert "API 0회" in out
