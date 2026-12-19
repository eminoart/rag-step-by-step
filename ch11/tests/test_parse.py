"""7장 읽기(parse.py): PDF 세 방법, HTML 표, 표 직렬화, 버전·시행일."""

from pathlib import Path

import pytest

from ragkit import pipeline
from ragkit.parse import (
    Doc, ReadConfig, Table, clean_page, continue_table, html_table,
    mark_versions, markdown_table, meta_from_text, pypdf_pages,
    read_folder, rows_text,
)

ROOT = Path(__file__).resolve().parents[1]
FIN = ROOT / "data/fintech"
RTE01 = FIN / "rates-deposit.pdf"


@pytest.fixture(scope="module")
def parsed():
    return {d.id: d for d in read_folder(FIN)}


def lines_with(text: str, *words: str) -> list[str]:
    return [ln for ln in text.splitlines()
            if all(w in ln for w in words)]


def test_plumber_rows_keep_rate_with_product(parsed):
    """rte-01: 정기예금 6개월은 2.85%, 플러스 6개월은 3.05%(실패 사례)."""
    text = parsed["rte-01"].text
    plain, = lines_with(text, "- 여울 정기예금:", "구간 6개월,")
    plus, = lines_with(text, "- 여울 정기예금 플러스:", "구간 6개월,")
    assert "기본금리 연 2.85%" in plain
    assert "기본금리 연 3.05%" in plus


def test_layout_mode_mixes_rows():
    """pypdf layout은 플러스 행 금리가 '여울 정기예금' 줄에 붙는다."""
    text = "\n".join(pypdf_pages(RTE01, "layout"))
    mixed = [ln for ln in text.splitlines()
             if "여울 정기예금" in ln and "플러스" not in ln
             and "6개월" in ln]
    assert any("3.05%" in ln for ln in mixed)


def test_page_break_row_gets_product_and_header(parsed):
    """2쪽 맨 위 '24개월' 행: 상품명·열 이름을 앞 쪽에서 이어 받는다."""
    text = parsed["rte-01"].text
    row, = lines_with(text, "- 여울 정기예금 플러스:", "24개월")
    assert "기본금리" in row
    assert "(이어서)" in text


def test_part1_reader_skips_pdf():
    ids = {d.id for d in pipeline.read_docs(FIN)}
    assert "rte-01" not in ids and "ter-04" in ids


def test_html_cells_are_split():
    """1부 HTML 읽기는 칸 글자가 붙는다('시행일내용')."""
    old = {d.id: d for d in pipeline.read_docs(FIN)}["spc-09"].text
    new = {d.id: d for d in read_folder(FIN)}["spc-09"].text
    assert "시행일내용" in old
    assert "시행일내용" not in new


def test_versions_and_status(parsed):
    old, now = parsed["old-01"], parsed["pds-02"]
    assert old.meta["number"] == now.meta["number"] == "PDS-02"
    assert old.meta["status"] == "superseded"
    assert now.meta["status"] == "current"
    assert parsed["faq-01"].meta["status"] == "current"  # 번호 없음


def test_missing_effective_date_is_not_an_error():
    docs = [Doc("a", "", "", {"number": "X-1", "effective": "2026-01-01"}),
            Doc("b", "", "", {"number": "X-1"})]
    mark_versions(docs)
    assert [d.meta["status"] for d in docs] == ["current", "superseded"]


def test_meta_from_text_reads_head_lines():
    text = "# 제목\n문서 번호: PDS-02\n판: 2026-10판\n시행일: 2026-10-01\n"
    assert meta_from_text(text) == {"number": "PDS-02",
                                    "version": "2026-10판",
                                    "effective": "2026-10-01"}


def test_clean_page_drops_header_and_page_number():
    page = "여울페이 상품설명서  PDS-02\n본문 한 줄\n\n- 1 / 2 -"
    assert clean_page(page, "PDS-02") == "본문 한 줄"
    assert clean_page("문서 번호: PDS-02\n글", "PDS-02").startswith("문서")


TABLE = Table("표 1. 금리", ["상품", "기간", "금리"],
              [["정기예금", "6개월", "연 2.85%"], ["정기예금", "12개월", ""]])


def test_three_serializations():
    assert rows_text(TABLE).splitlines() == [
        "표 1. 금리", "- 정기예금: 기간 6개월, 금리 연 2.85%",
        "- 정기예금: 기간 12개월"]  # 빈 칸은 건너뜀
    assert "| 상품 | 기간 | 금리 |\n| --- | --- | --- |" in \
        markdown_table(TABLE)
    assert "<th>상품</th>" in html_table(TABLE)
    assert "<td>연 2.85%</td>" in html_table(TABLE)


def test_continue_table_fills_blank_first_cell():
    last = Table("표 1.", ["상품", "기간"], [["플러스", "12개월"]])
    cont = Table("", ["", "24개월"], [["", "36개월"]])
    out = continue_table(cont, last, first_on_page=True)
    assert out.header == ["상품", "기간"]
    assert out.rows[0] == ["플러스", "24개월"]
    assert out.caption == "표 1. (이어서)"


def test_basic_config_matches_ladder_step_two():
    docs = read_folder(FIN, ReadConfig("basic", False, "rows", False))
    pdf = [d for d in docs if d.meta["format"] == "pdf"]
    assert len(pdf) == 20 and len(docs) == 62
    assert any("- 1 / 2 -" in d.text for d in pdf)  # 잡음이 남음
