"""8장 단계 중간 파일(_steps/)이 그 시점에 돌아가는지 확인한다."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ragkit.search import bm25 as final

STEP = Path(__file__).parents[1] / \
    "_steps/04-bm25-space/src/ragkit/search/bm25.py"

pytestmark = pytest.mark.skipif(not STEP.exists(),
                                reason="_steps/가 없는 사본")


def load_step():
    spec = importlib.util.spec_from_file_location("bm25_step", STEP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_step_has_no_kiwi():
    assert "kiwipiepy" not in STEP.read_text("utf-8")


def test_step_scores_same_as_final():
    step = load_step()
    docs = [step.space_tokens(t) for t in
            ("중도해지 이율 표", "만기 후 이율", "중도해지 수수료 중도해지")]
    query = step.space_tokens("중도해지 이율")
    assert np.allclose(step.BM25(docs).scores(query),
                       final.BM25(docs).scores(query))
    assert step.BM25(docs).search(query, 3) == \
        final.BM25(docs).search(query, 3)
