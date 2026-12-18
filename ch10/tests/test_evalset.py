"""평가 세트 만들기: 인용 위치, 2장 문항, 필터, 검토 시트, 동결(4장)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ragkit.eval import filters, synth
from ragkit.eval.evalset import (
    DocsChangedError, EvalItem, Evidence, FrozenChangedError, check_docs,
    file_hash, load_evalset, locate, make_evidence, read_items, save_items,
    seed_items, write_evalset,
)
from ragkit.eval.review_sheet import (
    ReviewError, apply_review, read_review, select, write_csv,
)
from conftest import FakeLLM
from ragkit.facts import load_facts
from ragkit.llm import Embeddings, Usage
from ragkit.labs.baseline import load_questions
from ragkit.pipeline import Doc, read_docs

ROOT = Path(__file__).parents[1]


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.chdir(ROOT)
    table = load_facts()
    docs = {d.id: d for d in read_docs(Path("data/policy"))}
    return table, docs


DOC = Doc("d1", "예시", "1. 연차는 3영업일 전까지\n   신청한다.\n- 하나.\n- 둘.")


def test_locate_forgives_spaces_and_list_marks():
    assert locate(DOC.text, "연차는 3영업일 전까지 신청한다.") == (3, 24)
    assert locate(DOC.text, "하나. 둘.") is not None  # 목록 두 줄
    assert locate(DOC.text, "연차는 5영업일 전까지") is None


def test_make_evidence_keeps_original_text():
    e = make_evidence(DOC, "'연차는 3영업일 전까지 신청한다.'")
    assert e.quote == DOC.text[e.start:e.end]
    assert "\n" in e.quote  # 원문 줄바꿈 그대로
    assert make_evidence(DOC, "없는 문장") is None


def test_seed_items_find_every_fact(corpus):
    table, docs = corpus
    seeds = seed_items(load_questions(), table, docs)
    assert [s.id for s in seeds] == [f"q{n:02d}" for n in range(1, 11)]
    for s in seeds:
        for e in s.evidence:
            assert docs[e.doc_id].text[e.start:e.end] == e.quote
    q06 = seeds[5]
    assert [e.doc_id for e in q06.evidence] == ["ntc-01", "reg-01"]
    assert seeds[9].evidence == [] and not seeds[9].answerable


def test_sampling_is_fixed_by_seed(corpus):
    table, docs = corpus
    one = synth.sample_tasks(docs, table)
    two = synth.sample_tasks(docs, table)
    assert one == two and len(one) == sum(synth.PLAN.values())
    other = synth.sample_tasks(docs, table, seed=1)
    assert [t.passages for t in other] != [t.passages for t in one]


def test_parse_marks_problems(corpus):
    _, docs = corpus
    task = synth.Task("c1", "사실", "real", [("reg-01", docs["reg-01"].text)])
    good = json.dumps({"question": "q", "answer": "a", "quotes": [
        {"doc_id": "reg-01", "quote": "연차는 하루, 반차(4시간), 반반차"
         "(2시간) 단위로 쓸 수 있다."}]}, ensure_ascii=False)
    assert synth.parse(task, good, docs).problem is None
    made_up = good.replace("하루", "이틀")
    assert synth.parse(task, made_up, docs).problem == "① 인용이 원문에 없음"
    assert synth.parse(task, "JSON 아님", docs).problem == "형식 오류"


def cand(question, quote, answer, doc_id="reg-01", start=0):
    c = synth.Candidate(synth.Task("c1", "사실", "demo", []),
                        question, answer)
    c.evidence = [Evidence(doc_id, start, start + len(quote), quote)]
    return c


def test_easy_and_number_filters(corpus):
    table, _ = corpus
    quote = "연차는 쓰려는 날의 3영업일 전까지 신청한다."
    easy = cand("연차는 쓰려는 날의 며칠 전까지 신청하나요?", quote, "3영업일 전")
    hard = cand("내일 쉬려면 언제 말해야 돼요?", quote, "3영업일 전")
    stray = cand("연차 언제 내요?", quote, "7영업일 전")
    filters.rule_filters([easy, hard, stray], table)
    assert easy.problem == "② 너무 쉬움"
    assert hard.problem is None
    assert stray.problem == "④ 숫자 불일치" and "7영" in stray.detail


class VectorLLM(FakeLLM):
    """질문마다 정해 둔 벡터를 돌려주는 가짜."""

    vectors = {"시드": [1, 0, 0], "가": [0, 1, 0], "가와 비슷": [0, 1, 0.3],
               "다름": [0, 0, 1], "시드 비슷": [1, 0.05, 0]}

    def embed(self, texts, *, task="document"):
        return Embeddings([self.vectors[t] for t in texts], "fake", Usage())


def test_duplicate_filter():
    a, b, c, d = (cand(q, "x", "") for q in
                  ["가", "가와 비슷", "다름", "시드 비슷"])
    filters.duplicate_filter(VectorLLM(), [a, b, c, d], ["시드"])
    assert [a.problem, b.problem, c.problem, d.problem] == [
        None, "③ 중복", None, "③ 중복"]
    assert "“가”와 코사인 0.96" in b.detail


def item(id_, kind, style="real", doc="reg-01"):
    ev = [Evidence(doc, 0, 10, "0123456789")]
    tags = {"type": kind, "style": style, "source": "synth",
            "difficulty": "-"}
    return EvalItem(id_, f"질문 {id_}", "답", ev, True, tags)


def test_select_quota_real_first_and_doc_cap():
    pool = [item("c1", "사실", "demo"), item("c2", "사실"),
            item("c3", "사실", "demo", "reg-02"), item("c4", "사실")]
    chosen, reserve = select(pool, [], {"사실": 2})
    assert [i.id for i in chosen] == ["c2", "c4"]  # 실제 말투 먼저
    assert [i.id for i in reserve] == ["c1", "c3"]
    capped, _ = select(pool, [item("q1", "사실")] * 2, {"사실": 3})
    assert [i.id for i in capped] == ["c2", "c3"]  # reg-01은 3개까지


def test_review_roundtrip(tmp_path, corpus):
    _, docs = corpus
    main = [item("c1", "사실"), item("c2", "사실"), item("c3", "절차")]
    reserve = [item("c9", "사실")]
    sheet = tmp_path / "review.csv"
    write_csv(sheet, main, reserve)
    rows = read_review(sheet)
    with pytest.raises(ReviewError, match="판정이 빠졌습니다"):
        apply_review(rows, {i.id: i for i in main + reserve}, docs)
    verdicts = {"c1": "유지", "c2": "버림", "c3": "고침", "c9": "유지"}
    for row in rows:
        row["판정"] = verdicts[row["id"]]
    rows[2]["고친 질문"] = "고친 질문"
    rows[2]["고친 근거"] = "reg-01: 연차는 하루, 반차(4시간)"
    items, tally = apply_review(rows, {i.id: i for i in main + reserve},
                                docs)
    assert [i.id for i in items] == ["c1", "c3", "c9"]  # c2 자리를 c9로
    assert items[1].question == "고친 질문"
    assert items[1].evidence[0].doc_id == "reg-01"
    assert tally["본 버림"] == 1 and tally["예비 유지"] == 1


def test_frozen_file_cannot_change(tmp_path):
    write_evalset("t-v1", [item("c1", "사실")], {"status": "frozen"},
                  tmp_path)
    items, meta = load_evalset("t-v1", tmp_path)
    assert meta["counts"]["items"] == 1 and items[0].id == "c1"
    path = tmp_path / "t-v1.jsonl"
    path.write_text(path.read_text("utf-8").replace("질문", "고친"), "utf-8")
    with pytest.raises(FrozenChangedError):
        load_evalset("t-v1", tmp_path)


def edit_doc(docs: dict, doc_id: str, at: int) -> list[Doc]:
    """문서 하나의 at번째 글자를 바꾼 사본(나머지는 그대로)."""
    doc = docs[doc_id]
    text = doc.text[:at] + "※" + doc.text[at + 1:]
    return [replace(d, text=text) if d.id == doc_id else d
            for d in docs.values()]


def test_check_docs_stops_when_docs_change(corpus):
    """문서가 바뀌면 근거가 어긋난 문항 id를 찍고 멈춘다."""
    _, docs = corpus
    items, meta = load_evalset("policy-v1")
    check_docs(items, meta, list(docs.values()))  # 그대로면 통과
    q01 = next(i for i in items if i.id == "q01").evidence[0]
    inside = edit_doc(docs, q01.doc_id, q01.start + 3)
    with pytest.raises(DocsChangedError, match=r"문항 \d+개: .*q01"):
        check_docs(items, meta, inside)
    tail = edit_doc(docs, "reg-01", len(docs["reg-01"].text) - 1)
    with pytest.raises(DocsChangedError, match="제자리에 있지만"):
        check_docs(items, meta, tail)  # 근거 밖 글자도 해시로 잡는다


FAQ_LINE = ("업무용 노트북에 문제가 생기면 사내 메신저의 #it-help 채널에 "
            "구체적인 고장 증상을 적어 올려 주시기 바랍니다.")


def reviewed(item_, fixed_evidence, docs):
    row = {"묶음": "본", "id": item_.id, "판정": "고침", "유형": "절차",
           "고친 질문": "", "고친 기대 답": "",
           "고친 근거": fixed_evidence}
    items, _ = apply_review([row], {item_.id: item_}, docs)
    return items[0]


def test_review_adds_alternative_evidence(corpus):
    _, docs = corpus
    original = make_evidence(docs["reg-08"], "지급된 장비에 고장이나 "
                             "이상이 발생한 경우")
    q08 = EvalItem("q08", "맥북 고장났는데 어디다 말해요?", "#it-help",
                   [original], True, {"type": "절차"})
    fixed = reviewed(q08, f'+alt faq-03 "{FAQ_LINE}"', docs)
    first, alt = fixed.evidence
    assert (first.doc_id, first.start, first.group) == (
        "reg-08", original.start, "g1")
    assert alt.doc_id == "faq-03" and alt.group == "g1"
    assert docs["faq-03"].text[alt.start:alt.end] == alt.quote
    two = EvalItem("t", "질문", "답", [original, original], True,
                   {"type": "절차"})
    with pytest.raises(ReviewError, match="번호가 필요합니다"):
        reviewed(two, f'+alt faq-03 "{FAQ_LINE}"', docs)
    second = reviewed(two, f'+alt 2 faq-03 "{FAQ_LINE}"', docs)
    assert [e.group for e in second.evidence] == [None, "g2", "g2"]
    with pytest.raises(ReviewError, match="찾지 못했습니다"):
        reviewed(q08, '+alt faq-03 "없는 문장"', docs)


def test_draft_has_no_groups_and_saves_same(tmp_path):
    """group이 없는 초안은 다시 써도 같은 파일(해시가 그대로)."""
    draft = ROOT / "evalsets/policy-v1-draft.jsonl"
    items = read_items(draft)
    assert all(e.group is None for i in items for e in i.evidence)
    save_items(tmp_path / "again.jsonl", items)
    assert file_hash(tmp_path / "again.jsonl") == file_hash(draft)
