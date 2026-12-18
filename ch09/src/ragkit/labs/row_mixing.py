"""f011 행 섞임을 추출 글과 넣은 청크로 본다(7장 그림 7-8).

uv run python -m ragkit.labs.row_mixing

rte-02(rates-loan.pdf) 1쪽 표 1을 pypdf layout으로 꺼낸 줄, PDF 20개
layout 글의 줄 맞춤 공백 비율, layout 칸이 f011에 넣은 검색 1위 청크와
답을 찍는다.
임베딩·답은 캐시에서 재생한다(키 불필요).
"""

import re

from ragkit.labs.fintech import (
    FIN_DIR, answer_run, costs, open_fintech, print_cost, search_run,
)
from ragkit.labs.parsers import RECIPES
from ragkit.parse import ReadConfig, pypdf_pages, read_folder

ITEM = "f011"
FILE = FIN_DIR / "rates-loan.pdf"
ROW = "800~899점"  # f011이 묻는 신용점수 구간
PAD = re.compile(r" {2,}")


def padding(text: str) -> float:
    """줄 맞춤 공백 비율: 두 칸 이상 이어진 공백에서 한 칸을 뺀 몫."""
    extra = sum(len(m.group()) - 1 for m in PAD.finditer(text))
    return extra / len(text) if text else 0.0


def show_line(line: str) -> str:
    """들여쓰기는 네 칸으로, 칸 사이 공백은 하나로 줄여 찍는다."""
    indent = "    " if line.startswith(" ") else ""
    mark = "  ◀" if ROW in line else ""
    return "  " + indent + " ".join(line.split()) + mark


def table_one(page: str) -> list[str]:
    """'표 1.' 줄부터 '표 2.' 줄 앞까지(빈 줄 뺌)."""
    lines = page.splitlines()
    start = next(n for n, ln in enumerate(lines) if ln.startswith("표 1."))
    end = next(n for n, ln in enumerate(lines) if ln.startswith("표 2."))
    return [ln for ln in lines[start:end] if ln.strip()]


def pdf_padding() -> float:
    docs = read_folder(FIN_DIR, ReadConfig("layout"))
    text = "".join(d.text for d in docs if d.meta["format"] == "pdf")
    return padding(text)


def main() -> None:
    page = pypdf_pages(FILE, "layout")[0]
    print(f"[layout 추출] rte-02 {FILE.name} 1쪽 표 1 (빈 줄 뺌, 공백은 "
          f"줄여 찍음, ◀ {ROW})")
    for line in table_one(page):
        print(show_line(line))
    print(f"[줄 맞춤 공백] PDF 20개 layout 글의 {pdf_padding():.0%} "
          "(두 칸 이상 이어진 공백에서 한 칸을 뺀 몫)")
    items, _ = open_fintech()
    log = costs()
    run = search_run(RECIPES[1], items, log)  # pypdf layout 칸
    item = next(i for i in items if i.id == ITEM)
    chunk = run.hits(item)[0].chunk
    print(f"[{ITEM} 넣은 청크] {run.recipe.name} 검색 1위 {chunk.doc_id}, "
          f"{len(chunk.text)}자(줄 맞춤 공백 {padding(chunk.text):.0%})")
    for line in chunk.text.splitlines():
        print(show_line(line))
    print("  (청크 끝)")
    row = answer_run(run, only={ITEM})[0]
    print(f"[{ITEM} 답] {row.text} (기대 {item.evidence[0].value})")
    print_cost(log)


if __name__ == "__main__":
    main()
