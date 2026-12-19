"""9장 실습 명령을 캐시에서 재생해 확인한다(키·모델·네트워크 불필요)."""

from ragkit.labs import (
    cross_encoder, llm_rank, rerank_colab, rerank_fail, rerank_ladder,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)
from test_ch09_units import FakeEncoder


def test_cross_encoder_f089(project, capsys, monkeypatch):
    out = run(cross_encoder, capsys, monkeypatch)
    assert "| 3 | pds-09 여울 체크카드 상품설명서 (정답) | 0.704 | 0.72 " \
        "| 1 |" in out
    assert "  정답 근거 순위: RRF 3 → A 1, 다시 고르는 데 0.41초(cpu×4)" \
        in out
    assert "[계산량] 질문 76개 × 청크 124개 = 9,424쌍" in out
    assert "불러오기" not in out  # 재생이면 모델을 부르지 않는다


def test_rerank_ladder_and_decision(project, capsys, monkeypatch):
    out = run(rerank_ladder, capsys, monkeypatch)
    assert "| RRF 후보 10 그대로 | 0.60 [0.48, 0.72] |" in out
    assert "| A 후보 20 | 0.63 [0.51, 0.75] | 0.75 [0.67, 0.83] |" in out
    assert "| B 후보 20 | 0.64 [0.52, 0.76] | 0.79 [0.73, 0.86] |" in out
    assert "| A 후보 20 | 0.88 | 1.00 | cpu×4 |" in out
    assert "| B 후보 50 | 21.48 | 23.62 | cpu×4 |" in out
    assert "  A 후보 10: Hit@1 -0.04 [-0.15, +0.07], MRR@10 -0.03 " \
        "[-0.10, +0.05], p95 0.48초 → 못 넘음" in out
    assert "  → 리랭커 A의 어느 칸도 넘지 못함: 2부 기본은 벡터 검색 그대로" \
        in out
    assert "  A 후보 20: 0.94 [0.88, 0.99]" in out
    assert "API 0회" in out


def test_llm_rank_column(project, capsys, monkeypatch):
    out = run(llm_rank, capsys, monkeypatch)
    assert "| LLM 후보 20 | 0.79 [0.69, 0.88] | 0.88 [0.82, 0.93] | " \
        "+0.12 [+0.03, +0.22] | +0.09 [+0.03, +0.15] | 0.72 | 0.81 " \
        "| $0.1387 |" in out
    assert "  LLM 칸 비용: 76문항 $0.1387, 질문당 $0.001825" in out
    assert "번호를 모두 받음 62, 일부만 받아 나머지를 원래 차례로 붙임 14, " \
        "JSON 깨짐 0" in out
    assert "API 0회" in out


def test_rerank_fail(project, capsys, monkeypatch):
    out = run(rerank_fail, capsys, monkeypatch)
    assert "[고침] f089 체크카드로" in out
    assert "  고침 6, 망침 9, 1위 맞음·틀림이 그대로 52" in out
    assert "형제 상품" not in out
    assert "API 0회" in out


def test_colab_lab_runs_with_fake_model(project, capsys, monkeypatch):
    """코랩 칸의 흐름만 확인한다(가짜 모델, 76문항 × 후보 셋)."""
    monkeypatch.setattr("ragkit.rerank.open_encoder",
                        lambda model, device: FakeEncoder())
    out = run(rerank_colab, capsys, monkeypatch, "--device", "cpu",
              "--cpu-questions", "2")
    assert "| B 후보 50 | cpu" in out  # torch가 있으면 cpu×코어 수
    assert "| B 후보 20(앞 2문항) | cpu" in out
    assert (project / "cache/ch09-rerank-colab.jsonl").exists()
