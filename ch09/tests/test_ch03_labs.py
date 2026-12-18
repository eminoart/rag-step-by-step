"""3장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요)."""

from pathlib import Path

import numpy as np
import pytest

from ragkit.labs import (
    batch_trap, dims, hand_calc, norms, prefix, scaled, speed,
)
from ragkit.labs.yardstick import found, missed, overlap

ROOT = Path(__file__).parents[1]


@pytest.fixture
def in_project(monkeypatch, tmp_path):
    """프로젝트 폴더에서 키 없이 실행한다. 비용 로그는 임시 폴더에."""
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    for module in (batch_trap, dims, prefix):
        monkeypatch.setattr(module, "LOG_DIR", tmp_path)
    monkeypatch.setattr("ragkit.labs.common.LOG_DIR", tmp_path)


def run(module, capsys, monkeypatch, *args) -> str:
    monkeypatch.setattr("sys.argv", [module.__name__, *args])
    module.main()
    return capsys.readouterr().out


def test_hand_calc(capsys, monkeypatch):
    out = run(hand_calc, capsys, monkeypatch)
    assert "3×4 + 4×3 = 24" in out
    assert "내적이 큰 순   B > A > C" in out
    assert "코사인이 큰 순 C > A > B" in out


def test_norms_are_one(in_project, capsys, monkeypatch):
    out = run(norms, capsys, monkeypatch)
    assert out.count("길이 최소 1.000000, 최대 1.000000") == 2
    assert "API 0회" in out


def test_scaled_breaks_inner_product(in_project, capsys, monkeypatch):
    out = run(scaled, capsys, monkeypatch)
    lines = out.splitlines()
    broken = next(x for x in lines if "길이 바꿈, 내적" in x)
    fixed = next(x for x in lines if "정규화 뒤 내적" in x)
    assert "겹침 5.0 / 5" not in broken  # 순위가 바뀐다
    assert "정답 문서 9 / 9   겹침 5.0 / 5" in fixed  # 정규화하면 복구


@pytest.mark.parametrize("module", [prefix, dims])
def test_experiments_replay(module, in_project, capsys, monkeypatch):
    out = run(module, capsys, monkeypatch)
    assert "기준" in out and "API 0회" in out


def test_batch_trap_merges(in_project, capsys, monkeypatch):
    out = run(batch_trap, capsys, monkeypatch)
    assert "글 3개 → 벡터 3개" in out
    assert "글 3개 → 벡터 1개 (오류 없음)" in out
    assert "ValueError: 글 3개에 벡터 1개" in out


def test_speed_small(capsys, monkeypatch):
    out = run(speed, capsys, monkeypatch,
              "--sizes", "1000", "--repeat", "2")
    assert "[환경] CPU" in out and "1,000" in out


class Chunk:
    def __init__(self, doc_id):
        self.doc_id = doc_id


def test_yardstick_counts():
    chunks = [Chunk("a"), Chunk("b"), Chunk("c")]
    questions = [{"id": "q1", "docs": ["a"]}, {"id": "q2", "docs": ["c"]},
                 {"id": "q3", "docs": []}]  # q3은 답 없는 문항
    rankings = [np.array([0, 1]), np.array([0, 1]), np.array([2, 1])]
    base = [np.array([0, 1]), np.array([2, 1]), np.array([2, 1])]
    assert found(questions, rankings, chunks) == (1, 2)
    assert missed(questions, rankings, chunks) == ["q2"]
    assert overlap(rankings, base) == pytest.approx(5 / 3)
