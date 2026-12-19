"""7장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요).

청킹 12칸(labs.chunking)은 오래 걸려 check.sh에서만 돌린다.
"""

import pytest

from ragkit.labs import (
    fintech_agreement, fintech_astra_labels, fintech_baseline,
    fintech_label_sheet,
    fintech_scoreboard, freeze_fintech, latest_only, make_fintech_evalset,
    parsers, row_mixing, tables,
)
from ragkit.labs.fintech import open_fintech

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)

DRAFT = "evalsets/fintech-v1-draft.jsonl"
SHEET = "evalsets/review/fintech-v1-review.csv"
SAMPLE = "evalsets/review/fintech-v1-judge-sample.json"


def test_evalset_replays_same_draft(project, capsys, monkeypatch):
    before = (project / DRAFT).read_bytes(), (project / SHEET).read_bytes()
    out = run(make_fintech_evalset, capsys, monkeypatch)
    assert "[④ 고르기] 79문항(표 근거 24, 조항 번호 10, 개정 충돌 9" in out
    assert "[⑤ 사람 검토] 21문항" in out
    assert "이미 검토한 시트가 있어(판정 21개)" in out
    assert "API 0회" in out
    after = (project / DRAFT).read_bytes(), (project / SHEET).read_bytes()
    assert after == before  # 판정이 든 시트는 그대로, 빈 시트는 -new로
    assert (project / "evalsets/review/fintech-v1-review-new.csv").exists()


def test_frozen_set_is_default(project):
    items, meta = open_fintech()
    assert meta["name"] == "fintech-v1" and len(items) == 76
    by_id = {i.id: i for i in items}
    assert {"f103", "f123", "f124"}.isdisjoint(by_id)
    assert by_id["f122"].answerable and by_id["f122"].facts == \
        ["eft.limit_basic"]
    assert by_id["f125"].evidence[0].value == "제11조 제2항"
    assert meta["changes"]["f128"] == "답 없음 → 사실"


def test_freeze_does_not_overwrite(project, capsys, monkeypatch):
    with pytest.raises(SystemExit, match="이미 동결했습니다"):
        run(freeze_fintech, capsys, monkeypatch, "--reviewer", "작가")


def test_baseline_cannot_see_pdf(project, capsys, monkeypatch):
    out = run(fintech_baseline, capsys, monkeypatch)
    assert "1부 read_docs가 읽은 문서 42개(PDF 20개는 건너뜀)" in out
    assert "| 근거가 PDF | 38 | 0.00 [0.00, 0.00] |" in out
    assert "API 0회" in out


def test_parsers_show_row_mixing(project, capsys, monkeypatch):
    out = run(parsers, capsys, monkeypatch)
    assert "pypdf layout: 틀림 | 답: 기대 값 없음 | 청크: 기대 값 있음\n" \
        "      신용점수 800~899점 구간의 여울 비상금대출 금리는 연 6.3%" in out
    # f095: 옛 값을 먼저 말하고 새 값을 덧붙인 답은 맞음(잘리지 않음)
    assert "    기대 50만 원~500만 원(pds-07) · 이전 버전 값 50만 원~300만 원" \
        "(old-02)" in out
    assert "pypdf 기본: 맞음 | 답: 기대 값 있음, 옛 값 있음 |" in out
    assert "pypdf layout: 틀림 | 답: 기대 값 없음, 옛 값 있음 |" in out
    assert "원까지입니다. [2]\n    pypdf layout:" in out
    assert "| pdfplumber 표 | 청크 131개, 평균 414자 | 1.00 [1.00, 1.00] |" \
        in out
    assert "API 0회" in out


def test_row_mixing_shows_layout_lines(project, capsys, monkeypatch):
    out = run(row_mixing, capsys, monkeypatch)
    assert "      800~899점 연 8.90%  ◀\n  여울 비상금대출\n" in out
    assert "PDF 20개 layout 글의 31%" in out
    assert "      800~899점 연 6.3  ◀\n  (청크 끝)" in out
    assert "[f011 답] 신용점수 800~899점 구간의 여울 비상금대출 금리는 " \
        "연 6.3%입니다. [1] (기대 연 8.90%)" in out
    assert "API 0회" in out


def test_tables_replay_vision(project, capsys, monkeypatch):
    out = run(tables, capsys, monkeypatch)
    assert "| (라) 그림 → Markdown 표 | 0.97 [0.91, 1.00] |" in out
    assert "PNG 150dpi, 20쪽: 입력 23,820토큰" in out
    assert "API 0회" in out


def test_latest_only_drops_old_versions(project, capsys, monkeypatch):
    out = run(latest_only, capsys, monkeypatch)
    assert "| ⑤ + 최신 버전만 검색 | 1.00 [1.00, 1.00] | 0/8 | 0/8 | 5/8 |" \
        in out
    assert "[인용 이름]" in out and "PDS-07 · 1. 상품 개요 · 1쪽" in out


def test_label_sheet_is_same_and_empty(project, capsys, monkeypatch):
    sheet = project / fintech_label_sheet.SHEET
    before = sheet.read_bytes(), (project / SAMPLE).read_bytes()
    out = run(fintech_label_sheet, capsys, monkeypatch)
    assert "[바꾼 답] 10건(인용 청크에 없는 값)" in out
    assert (sheet.read_bytes(), (project / SAMPLE).read_bytes()) == before


def test_astra_labels_replay_same_sheet(project, capsys, monkeypatch):
    a = project / fintech_label_sheet.SHEET
    astra = project / fintech_astra_labels.ASTRA_SHEET
    before = a.read_bytes(), astra.read_bytes()
    out = run(fintech_astra_labels, capsys, monkeypatch)
    assert "사람 라벨이 아니라 세 번째 모델" in out
    assert "   1 f125 틀림 · 모두 뒷받침" in out
    assert "[집계] 정답성: 맞음 8, 틀림 2" in out
    assert "[집계] 충실도: 모두 뒷받침 7, 일부 0, 아님 0, 해당 없음 3" in out
    assert "API 0회, 캐시 10회" in out
    assert (a.read_bytes(), astra.read_bytes()) == before  # A는 빈 채로


def test_agreement_with_third_model(project, capsys, monkeypatch):
    out = run(fintech_agreement, capsys, monkeypatch)
    assert "30건 충실도: 27건, 일치율 0.96 [0.89, 1.00], κ 0.92" in out
    assert "gemini: 9/10건 잡음, 놓친 답 f052" in out
    assert "gpt: 9/10건 잡음, 놓친 답 f052" in out
    assert "  충실도: 자동 채점" in out
    assert "[④ 세 번째 모델] gpt-6.2-astra가 매긴 10건" in out
    assert "사람 라벨이 아니라 세 번째 모델" in out
    assert "Astra 대 Gemini 정답성: 10건, 일치율 1.00" in out
    assert "Astra 대 GPT 충실도: 7건, 일치율 1.00 [1.00, 1.00], κ 계산 " \
        "불가" in out
    assert "API 0회" in out
    saved, = (project / "runs/fintech-v1").glob("*-ch07-agreement.json")
    assert '"rater": "gpt-6.2-astra"' in saved.read_text("utf-8")


def test_agreement_waits_without_astra_sheet(project, capsys, monkeypatch):
    (project / fintech_astra_labels.ASTRA_SHEET).unlink()
    out = run(fintech_agreement, capsys, monkeypatch)
    assert "[④ 세 번째 모델] 라벨 대기" in out


def test_scoreboard_before_agreement(project, capsys, monkeypatch):
    out = run(fintech_scoreboard, capsys, monkeypatch)
    assert "| 정답성 | 0.72 [0.60, 0.84] | 0.60 [0.48, 0.72] |" in out
    assert "일치도 대기" in out  # 사본에는 일치도 실행 기록이 없다
    assert "답 없음 거절 9/9" in out
    assert "API 0회" in out
