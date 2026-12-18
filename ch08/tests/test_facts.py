"""사실표 읽기·찾기와 문서 대조(네트워크 없음)."""

import json
from dataclasses import replace
from pathlib import Path

from ragkit.facts import contains, load_facts, numbers_with_unit
from ragkit.labs.check_docs import find_problems, stray_numbers
from ragkit.pipeline import read_docs

ROOT = Path(__file__).parents[1]
TABLE = load_facts(ROOT / "data" / "facts.toml")


def test_contains_ignores_spaces_and_commas():
    assert contains("하루 4만원", "4만 원")
    assert contains("40,000원까지", "40000원")


def test_number_phrase_needs_its_own_digits():
    assert not contains("연차 15일", "5일")  # 15일 속 5일은 아님
    assert contains("휴가 5일", "5일")


def test_numbers_skip_articles_and_list_markers():
    text = "## 제3조 (사용)\n1. 반차는 4시간이다. 2항에 따라 제3자"
    assert numbers_with_unit(text) == {"4시"}


def test_fact_table_shape():
    kinds = [doc.kind for doc in TABLE.docs]
    assert len(kinds) == 36
    assert kinds.count("규정") == 18 and kinds.count("온보딩") == 8
    assert kinds.count("FAQ") == 6 and kinds.count("개정 공지") == 4
    keys = [f.key for doc in TABLE.docs for f in doc.facts]
    assert len(keys) == len(set(keys))
    for doc in TABLE.docs:
        for fact in doc.facts:
            assert fact.value in fact.text, fact.key


def test_policy_docs_match_fact_table():
    docs = read_docs(ROOT / "data" / "policy")
    assert find_problems(docs, TABLE) == []


def test_stray_number_is_caught():
    docs = {d.id: d for d in read_docs(ROOT / "data" / "policy")}
    spec = next(s for s in TABLE.docs if s.id == "reg-05")
    doc = replace(docs["reg-05"], text=docs["reg-05"].text + " 7만 원")
    assert stray_numbers(doc, spec) == {"7만"}


def test_questions_point_to_known_facts():
    path = ROOT / "data" / "questions" / "ch02.jsonl"
    questions = [json.loads(line) for line in path.read_text("utf-8")
                 .splitlines()]
    assert [q["type"] for q in questions].count("demo") == 3
    assert [q["type"] for q in questions].count("real") == 7
    doc_ids = {doc.id for doc in TABLE.docs}
    for q in questions:
        for key in q["facts"] + q["outdated"]:
            TABLE.fact(key)  # 없으면 KeyError
        assert set(q["docs"]) <= doc_ids
        assert q["answerable"] == bool(q["facts"])
        assert q.get("expect", "yes") in ("yes", "no")
    with_expect = [q["id"] for q in questions if "expect" in q]
    assert with_expect == ["q04", "q05", "q06", "q07"]  # 예/아니요 질문
