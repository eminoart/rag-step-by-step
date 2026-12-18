"""7장 실습의 작은 함수: 바꾼 답 만들기, 동결 반영, 옛 값 찾기."""

import pytest

from ragkit.eval.evalset import EvalItem, Evidence
from ragkit.labs.fintech_label_sheet import alter, shifted
from ragkit.labs.freeze_fintech import apply
from ragkit.labs.latest_only import has_old


def item(i, kind="표 근거", value="연 2.85%", outdated=()):
    return EvalItem(i, "질문", f"답은 {value}입니다.",
                    [Evidence("rte-01", 0, 1, "", value=value)], True,
                    {"type": kind}, ["k"], list(outdated))


def test_shifted_keeps_shape():
    assert shifted("2.85%", 3) == "5.85%"
    assert shifted("0.20%p", 3) == "0.50%p"
    assert shifted("9만 원", 3) == "3만 원"  # 1~9 안에서 돈다


def test_alter_swaps_a_cited_value_for_an_absent_one():
    text, old, new = alter("기본금리는 연 2.85%입니다.", "연 2.85% 연 5.85%")
    assert (old, new) == ("2.85%", "6.85%")  # 5.85%는 청크에 있어 건너뜀
    assert text == "기본금리는 연 6.85%입니다."
    assert alter("청크에 없는 연 1.00%", "연 2.85%") is None


def row(i, verdict, question="", answer="", **fixes):
    return {"id": i, "판정": verdict, "고친 질문": question,
            "고친 기대 답": answer} | fixes


class Doc:
    def __init__(self, i, text):
        self.id, self.text = i, text


DOCS = {"faq-02": Doc("faq-02", "Q. 바꿀 수 있나요?\n요일은 바꿀 수 "
                                "없습니다.\n")}


def no_answer(i):
    return EvalItem(i, "요일 바꿔요?", "문서에 없음.", [], False,
                    {"type": "답 없음", "table": False}, [], [])


def test_apply_keeps_fixes_and_drops_without_reserve():
    draft = [item("f001"), item("f002"), item("f003", "사실")]
    rows = [row("f001", "고침", "새 질문"), row("f002", "버림")]
    items, tally, changes = apply(draft, rows, DOCS, [])
    assert [i.id for i in items] == ["f001", "f003"]  # 예비로 채우지 않음
    assert items[0].question == "새 질문"
    assert tally == {"고침": 1, "버림": 1, "자동 유지": 1}
    assert changes == {"f001": "고침", "f002": "버림"}


def test_apply_turns_no_answer_into_answerable():
    fix = {"고친 유형": "사실", "고친 태그": "",
           "고친 근거": "faq-02 : 요일은 바꿀 수 없습니다"}
    rows = [row("f128", "고침", answer="요일은 바꿀 수 없습니다.", **fix)]
    facts = [{"key": "faq.day", "doc_id": "faq-02",
              "value": "요일은 바꿀 수 없습니다"}]
    (it,), _, changes = apply([no_answer("f128")], rows, DOCS, facts)
    assert it.answerable and it.tags["type"] == "사실"
    assert it.evidence[0].quote == "요일은 바꿀 수 없습니다."
    assert it.evidence[0].value == "요일은 바꿀 수 없습니다"
    assert it.facts == ["faq.day"]
    assert changes == {"f128": "답 없음 → 사실"}


def test_apply_stops_when_answerable_without_evidence():
    rows = [row("f128", "고침", answer="바꿀 수 없습니다.",
                **{"고친 유형": "사실"})]
    with pytest.raises(SystemExit, match="근거가 없습니다"):
        apply([no_answer("f128")], rows, DOCS, [])


def test_apply_stops_when_value_lost():
    with pytest.raises(SystemExit, match="근거 값"):
        apply([item("f001")], [row("f001", "고침", answer="모름")], {}, [])


def test_apply_stops_on_blank_verdict():
    with pytest.raises(SystemExit, match="판정이 빠졌거나"):
        apply([item("f001")], [row("f001", "")], {}, [])


class Row:
    def __init__(self, it, text):
        self.item, self.text = it, text


def test_has_old_ignores_same_text_as_now():
    it = item("f099", "개정 충돌", "연 2.85%", ["old.6m"])
    assert has_old(Row(it, "예전 연 3.00%, 지금 연 2.85%"),
                   {"old.6m": "연 3.00%"})
    assert not has_old(Row(it, "지금 연 2.85%"), {"old.6m": "연 3.00%"})


# ---- 세 번째 모델 라벨(결정 day6-11)

def sheet_row(**labels):
    return {"번호": 1, "id": "f001", "질문": "질문", "기대 답": "기대",
            "답": "답 [1]", "인용 청크": "[1] 청크", "정답성": "",
            "충실도": "", "이유": ""} | labels


def test_astra_prompt_has_sheet_rubric_and_choices():
    from ragkit.eval.judge import RUBRIC
    from ragkit.labs.fintech_astra_labels import prompt
    text = prompt(sheet_row())
    assert all(f"{n}. {line}" in text for n, line in enumerate(RUBRIC, 1))
    assert "모두 뒷받침·일부·아님·해당 없음 중 하나" in text
    assert "[인용 청크]\n[1] 청크" in text


def test_astra_parse_accepts_only_sheet_values():
    from ragkit.labs.fintech_astra_labels import SCHEMA, parse
    assert SCHEMA["properties"]["faith"]["enum"][-1] == "해당 없음"
    got = parse('{"reason": "두 줄\\n이유", "correct": "맞음", '
                '"faith": "일부"}')
    assert got == {"정답성": "맞음", "충실도": "일부", "이유": "두 줄 이유"}
    assert parse('{"reason": "", "correct": "부분", "faith": "일부"}') \
        is None
    assert parse("JSON 아님") is None


def test_astra_retries_then_stops(fake_llm, tmp_path):
    from ragkit.cache import CachedLLM
    from ragkit.labs.fintech_astra_labels import label
    llm = CachedLLM(fake_llm, tmp_path / "astra.jsonl")
    fake_llm.reply = '{"reason": "r", "correct": "맞음", "faith": "아님"}'
    assert label(llm, sheet_row())["충실도"] == "아님"
    fake_llm.reply = "깨진 답"
    with pytest.raises(SystemExit):
        label(llm, sheet_row(질문="다른 질문"))
    assert fake_llm.generate_calls == 3  # 성공 1 + 실패 2번(재시도)


def test_filled_sheet_markdown_shows_labels(tmp_path):
    from ragkit.eval.labels import write_markdown
    md = tmp_path / "s.md"
    write_markdown(md, [sheet_row(), sheet_row(번호=2, 정답성="틀림",
                                               충실도="일부", 이유="값")],
                   "제목")
    text = md.read_text("utf-8")
    assert "- 정답성: [ ] 맞음  [ ] 틀림" in text  # 빈 줄은 그대로
    assert "- 정답성: 틀림\n- 충실도: 일부\n- 이유: 값" in text
