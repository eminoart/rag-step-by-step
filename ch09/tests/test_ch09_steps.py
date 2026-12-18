"""9장 단계 중간 파일(_steps/)이 그 시점에 돌아가는지 확인한다."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from ragkit.rerank import SMALL, Reranker
from test_ch09_units import FakeEncoder

STEP = Path(__file__).parents[1] / \
    "_steps/02-rerank-plain/src/ragkit/rerank.py"

pytestmark = pytest.mark.skipif(not STEP.exists(),
                                reason="_steps/가 없는 사본")


def load_step(monkeypatch):
    # 기본 설치에는 sentence-transformers가 없어 가짜 모듈로 바꿔 둔다
    fake = ModuleType("sentence_transformers")
    fake.CrossEncoder = object
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    spec = importlib.util.spec_from_file_location("rerank_step", STEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_pins_same_model(monkeypatch):
    step = load_step(monkeypatch)
    assert (step.MODEL, step.REVISION) == (SMALL.name, SMALL.revision)
    assert "cache" not in STEP.read_text("utf-8").split('"""')[2]


def test_step_orders_same_as_final(monkeypatch, tmp_path):
    step = load_step(monkeypatch)
    chunks = [SimpleNamespace(text=t) for t in ("a", "ccc", "bb")]
    candidates = [(0, 0.9), (1, 0.5), (2, 0.1)]
    final = Reranker(SMALL, tmp_path / "r.jsonl")
    final.encoder = FakeEncoder()
    new, _ = final.rerank("질문", candidates, chunks)
    assert step.rerank(FakeEncoder(), "질문", candidates, chunks) == new
