"""15장 라우터(보고용 칸) 단위 테스트. 키·네트워크 불필요."""

import pytest

from ragkit.cache import CachedLLM
from ragkit.labs import ch15_rules as rules
from ragkit.router import (
    FALLBACK, LABELS, ROUTES, classify, read_label, route, router_config,
)


def test_labels_and_routes_fixed():
    assert LABELS == ("단순", "다중 홉", "답 없음")
    assert ROUTES == {"단순": rules.BASELINE, "다중 홉": rules.AGENT,
                      "답 없음": rules.BASELINE}
    assert route("다중 홉") == "에이전트"
    assert FALLBACK == "단순"


def test_read_label_falls_back():
    assert read_label('{"label": "다중 홉"}') == "다중 홉"
    assert read_label('{"label": "모름"}') == FALLBACK
    assert read_label("깨진 글") == FALLBACK
    assert read_label("[1, 2]") == FALLBACK


def test_classify_uses_router_config(fake_llm, tmp_path):
    fake_llm.gen_config = router_config()
    fake_llm.reply = '{"label": "답 없음"}'
    llm = CachedLLM(fake_llm, tmp_path / "router.jsonl")
    assert classify(llm, "회사 복지포인트는요?") == "답 없음"
    assert classify(llm, "회사 복지포인트는요?") == "답 없음"
    assert fake_llm.generate_calls == 1  # 두 번째는 캐시


def test_classify_rejects_other_config(fake_llm, tmp_path):
    llm = CachedLLM(fake_llm, tmp_path / "router.jsonl")
    with pytest.raises(ValueError):
        classify(llm, "질문")
