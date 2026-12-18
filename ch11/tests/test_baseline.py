"""판정 규칙과 baseline 실행을 가짜 공급자로 확인한다(네트워크 없음)."""

import json
from pathlib import Path

import pytest

from conftest import FakeLLM
from ragkit.cache import CachedLLM
from ragkit.facts import load_facts
from ragkit.labs import baseline
from ragkit.labs.verdict import conclusion, judge, refused
from ragkit.pipeline import Chunk, Hit, PipelineConfig, read_docs

ROOT = Path(__file__).parents[1]
TABLE = load_facts(ROOT / "data" / "facts.toml")
DOCS = {d.id: d for d in read_docs(ROOT / "data" / "policy")}
Q_LEAVE = {"id": "q", "answerable": True, "facts": ["leave.apply_deadline"],
           "outdated": [], "docs": ["reg-01"]}
Q_REMOTE = {"id": "q", "answerable": True, "facts": ["ntc2.days"],
            "outdated": ["remote.days_old"], "docs": ["ntc-02"]}
Q_CARRY = {"id": "q", "answerable": True, "expect": "yes",
           "facts": ["ntc1.carryover"], "outdated": [], "docs": ["ntc-01"]}
Q_NONE = {"id": "q", "answerable": False, "facts": [], "outdated": [],
          "docs": []}


def hit(doc_id: str, text: str) -> Hit:
    return Hit(Chunk(doc_id, 0, len(text), text), 0.5)


def test_right_fact_is_correct():
    v = judge(Q_LEAVE, "3영업일 전까지 신청하세요.", TABLE, DOCS,
              [hit("reg-01", "쓰려는 날의 3영업일 전까지")])
    assert (v.label, v.correct, v.cause) == ("맞음", True, "-")


def test_old_rule_is_wrong():
    v = judge(Q_REMOTE, "재택은 주 2일까지입니다.", TABLE, DOCS,
              [hit("reg-03", "재택근무는 주 2일까지")])
    assert (v.label, v.cause, v.evidence) == ("틀림", "검색", "못 찾음")


def test_wrong_answer_with_evidence_in_chunk_is_answer_side():
    hits = [hit("ntc-02", "주 2일에서 주 3일로 늘린다")]
    v = judge(Q_REMOTE, "주 2일까지만 됩니다.", TABLE, DOCS, hits)
    assert (v.label, v.cause, v.evidence) == ("틀림", "답변", "청크 안")


def test_found_doc_but_not_the_part():
    hits = [hit("reg-01", "근속 5년마다 리프레시 휴가")]
    v = judge(Q_LEAVE, "모르겠습니다.", TABLE, DOCS, hits)
    assert (v.label, v.evidence, v.cause) == (
        "모른다고 함", "문서만", "검색")


def test_no_docs_and_confident_is_made_up():
    v = judge(Q_LEAVE, "보통 하루 전까지 신청합니다.", TABLE, DOCS)
    assert (v.label, v.review, v.cause) == ("지어냄", True, "-")


def test_unanswerable_refusal_is_correct():
    v = judge(Q_NONE, "문서에 나와 있지 않아 알 수 없습니다.", TABLE, DOCS,
              [hit("reg-06", "복지")])
    assert (v.label, v.correct) == ("모른다고 함", True)


def test_unanswerable_answer_is_made_up():
    v = judge(Q_NONE, "월 5만 원을 지원합니다.", TABLE, DOCS, [])
    assert (v.label, v.correct, v.cause) == ("지어냄", False, "답변")


def test_refusal_phrases():
    assert refused("해당 내용은 문서에 명시되어 있지 않습니다")
    assert not refused("네, 가능합니다.")


@pytest.mark.parametrize("text, said", [
    ("아니요, 다 넘어가지 않습니다. 최대 10일까지 이월됩니다.", "no"),
    ("네, 사용 가능합니다. 다만 3영업일 전까지 신청합니다.", "yes"),
    ("반차는 자유롭게 사용할 수 있습니다. 다만 3영업일 전…", "yes"),
    ("**내일은 안 됩니다.** 3영업일 전까지 신청해야 합니다.", "no"),
    ("연차 이월 한도는 최대 10일입니다.", None),
])
def test_conclusion_reads_first_sentence(text, said):
    assert conclusion(text) == said


def test_yes_no_opposite_conclusion_needs_review():
    hits = [hit("ntc-01", "최대 10일까지 이월")]
    text = "아니요, 다 넘어가지 않습니다. 최대 10일까지 이월됩니다."
    v = judge(Q_CARRY, text, TABLE, DOCS, hits)
    assert (v.label, v.correct, v.review) == ("맞음", True, True)
    assert v.note == "결론 반대(기대: 예)"


def test_yes_no_missing_conclusion_needs_review():
    v = judge(Q_CARRY, "이월 한도는 최대 10일입니다.", TABLE, DOCS,
              [hit("ntc-01", "최대 10일까지 이월")])
    assert (v.label, v.review, v.note) == (
        "맞음", True, "결론 없음(기대: 예)")


def test_yes_no_matching_conclusion_is_plain_correct():
    v = judge(Q_CARRY, "네, 최대 10일까지 넘어갑니다.", TABLE, DOCS,
              [hit("ntc-01", "최대 10일까지 이월")])
    assert (v.label, v.review, v.note) == ("맞음", False, "")


@pytest.fixture
def in_project(monkeypatch):
    monkeypatch.chdir(ROOT)  # data/ 경로가 프로젝트 기준


def test_run_saves_both_modes(in_project, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(baseline, "RUN_FILE", tmp_path / "run.jsonl")
    monkeypatch.setattr("ragkit.labs.rag.INDEX_PATH", tmp_path / "ix")
    fake = FakeLLM()
    fake.reply = "모르겠습니다."
    llm = CachedLLM(fake, tmp_path / "c.jsonl")
    questions = baseline.load_questions()
    rows = baseline.run(llm, questions, PipelineConfig())
    assert len(rows) == 20
    assert {r["mode"] for r in rows} == {"문서 없이", "v0"}
    assert all(len(r["hits"]) == 5 for r in rows if r["mode"] == "v0")
    assert (tmp_path / "ix.npy").exists()
    baseline.print_table(questions, rows)
    baseline.print_scores(questions, rows)
    out = capsys.readouterr().out
    assert all(r["checked_by"] == "자동" for r in rows)  # 리뷰 전
    assert "데모형 3문항: 0 / 0" in out
    assert "실제형 7문항: 1 / 1" in out  # 답 없는 q10만 맞음


def test_review_file_overrides(tmp_path):
    review = tmp_path / "r.toml"
    review.write_text(
        '[[review]]\nid = "q01"\nmode = "v0"\nlabel = "틀림"\n'
        'correct = false\ncause = "답변"\n', "utf-8")
    rows = [{"id": "q01", "mode": "v0", "label": "맞음", "correct": True,
             "cause": "-", "note": "", "review": True,
             "checked_by": "자동"}]
    [row] = baseline.apply_review(rows, review)
    assert (row["label"], row["checked_by"]) == ("틀림", "사람")
    assert baseline.mark(row) == "틀림*"


def test_saved_run_matches_review_file(in_project):
    """저장된 결과에 리뷰 파일의 사람 판정이 들어 있다(q04·q06 v0)."""
    rows = [json.loads(line) for line in baseline.RUN_FILE.read_text(
        "utf-8").splitlines()]
    by_human = {(r["id"], r["mode"]) for r in rows
                if r["checked_by"] == "사람"}
    assert by_human == {("q04", "v0"), ("q06", "v0")}
