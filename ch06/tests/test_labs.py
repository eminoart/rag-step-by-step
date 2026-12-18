"""1장 실습 명령을 가짜 공급자로 확인한다(네트워크 없음)."""

from pathlib import Path

import numpy as np
import pytest

from ragkit.cache import CachedLLM
from ragkit.labs.ask import SYSTEM, ask, build_prompt
from ragkit.labs.common import read_doc
from ragkit.labs.similarity import cosine_table
from ragkit.labs.tokens import PAIRS, count_pairs

ROOT = Path(__file__).parents[1]


def test_prompt_without_doc_is_just_the_question():
    assert build_prompt("연차는?") == "연차는?"


def test_prompt_puts_doc_before_question():
    prompt = build_prompt("연차는?", "제3조 반차")
    assert prompt.index("제3조 반차") < prompt.index("연차는?")


def test_ask_five_times_sends_five_requests(tmp_path, fake_llm):
    llm = CachedLLM(fake_llm, tmp_path / "c.jsonl")
    answers = ask(llm, "연차는?", times=5)
    assert fake_llm.generate_calls == 5
    assert len({a.text for a in answers}) == 5


def test_ask_again_replays_from_cache(tmp_path, fake_llm):
    path = tmp_path / "c.jsonl"
    first = ask(CachedLLM(fake_llm, path), "연차는?", times=5)
    again = ask(CachedLLM(fake_llm, path), "연차는?", times=5)
    assert fake_llm.generate_calls == 5
    assert [a.text for a in first] == [a.text for a in again]


def test_system_prompt_says_company_is_fictional():
    assert "가상" in SYSTEM


def test_cosine_table():
    table = cosine_table([[1, 0], [1, 1], [0, 3]])
    assert np.allclose(np.diag(table), 1)
    assert np.allclose(table, table.T)
    assert np.isclose(table[0, 1], 1 / np.sqrt(2))
    assert np.isclose(table[0, 2], 0)


class FakeCounter:
    def count_tokens(self, text):
        return len(text) // 2


def test_count_pairs():
    rows = count_pairs(FakeCounter())
    assert len(rows) == len(PAIRS)
    ko, ko_tokens, en, en_tokens = rows[0]
    assert ko_tokens == len(ko) // 2 and en_tokens == len(en) // 2


def test_policy_doc_is_marked_fictional():
    doc = (ROOT / "data" / "policy" / "leave.md").read_text("utf-8")
    assert "가상의 회사 윤슬웍스" in doc


def test_missing_doc_gives_friendly_message(tmp_path):
    with pytest.raises(SystemExit) as error:
        read_doc(tmp_path / "없는.md")
    message = str(error.value)
    assert "문서 파일을 찾지 못했습니다" in message
    assert "프로젝트 폴더" in message
