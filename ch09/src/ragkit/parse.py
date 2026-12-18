"""문서 파싱(7장): 형식마다 읽고, 표를 글로 펴고, 조·항 머리를 지킨다.

1부 read_docs(pipeline.py)는 .md·.html만 읽고 HTML 표 칸 글자를 붙인다.
여기서는 형식마다 읽는 법을 고를 수 있게 한다(ReadConfig).
  pdf     None(읽지 않음, 1부) · basic · layout(pypdf) · plumber
  tables  표를 글로 펴는 법: rows(행마다 문장) · markdown · html
  clean   PDF 머리글·쪽 번호 줄 지우기
문서 정보(문서 번호·판·시행일·상태)는 Doc.meta에 둔다(메타데이터).
"""

import re
from dataclasses import dataclass, field
from html import escape
from html.parser import HTMLParser
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

from ragkit import pipeline

PDF_MODES = (None, "basic", "layout", "plumber")
TABLE_STYLES = ("rows", "markdown", "html")
# 본문 머리 줄에서 읽는 문서 정보(md·html·pdf 모두 같은 말을 쓴다)
META_LINES = {"문서 번호": "number", "판": "version", "시행일": "effective",
              "마지막 수정": "updated", "공지일": "notice_date"}
PAGE_NUMBER = re.compile(r"^- \d+ / \d+ -$")


@dataclass(frozen=True)
class Doc(pipeline.Doc):
    """1부 Doc(id·title·text) + 문서 정보."""

    meta: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class ReadConfig:
    pdf: str | None = "plumber"
    html_tables: bool = True  # False면 1부처럼 칸 글자가 붙는다
    tables: str = "rows"
    clean: bool = True


@dataclass
class Table:
    caption: str  # "표 1. 수신상품 기본금리와 최고 금리"
    header: list[str]
    rows: list[list[str]]


def read_folder(folder: Path, config: ReadConfig = ReadConfig(),
                page_tables: dict | None = None) -> list[Doc]:
    """폴더의 문서를 읽는다. page_tables는 그림으로 옮긴 표(7장 그림 경로):
    {(문서 id, 쪽 번호): Markdown 표 글}. 그 쪽의 표만 이 글로 바꾼다."""
    if config.pdf not in PDF_MODES or config.tables not in TABLE_STYLES:
        raise ValueError(f"pdf는 {PDF_MODES}, tables는 {TABLE_STYLES}")
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix == ".md":
            docs.append(read_markdown(path))
        elif path.suffix == ".html":
            docs.append(read_html(path, config))
        elif path.suffix == ".pdf" and config.pdf:
            docs.append(read_pdf(path, config, page_tables or {}))
    return mark_versions(docs)


# ---- 문서 정보

def meta_from_text(text: str) -> dict:
    """'- 문서 번호: SPC-02', '시행일: 2026-04-01' 같은 줄을 읽는다."""
    meta = {}
    for line in text.splitlines()[:12]:  # 머리 줄은 맨 위에만 있다
        name, sep, value = line.strip(" -·").partition(":")
        if sep and name.strip() in META_LINES:
            meta[META_LINES[name.strip()]] = value.strip()
    return meta


def mark_versions(docs: list[Doc]) -> list[Doc]:
    """같은 문서 번호가 여럿이면 시행일이 가장 늦은 판만 current."""
    latest: dict[str, str] = {}
    for d in docs:
        number, day = d.meta.get("number"), d.meta.get("effective", "")
        if number:
            latest[number] = max(latest.get(number, ""), day)
    for d in docs:
        number = d.meta.get("number")
        old = number and d.meta.get("effective", "") < latest[number]
        d.meta["status"] = "superseded" if old else "current"
    return docs


# ---- Markdown·HTML

def read_markdown(path: Path) -> Doc:
    base = pipeline._read_markdown(path)  # 1부와 같은 글
    meta = {"format": "md", **meta_from_text(base.text)}
    return Doc(base.id, base.title, base.text, meta)


class _HtmlParser(pipeline._TextParser):
    """1부 파서 + 표는 칸마다 나눠 모으고, 제목은 '## '를 붙인다."""

    def __init__(self, style: str):
        super().__init__()
        self.style = style
        self.table: Table | None = None
        self.cell: list[str] | None = None
        self.in_caption = False

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.table = Table("", [], [])
        elif self.table is None and tag in ("h1", "h2", "h3") \
                and not self.skip:  # 제목은 md처럼 '## '로(조·항 머리)
            self.parts.append("\n" + "#" * int(tag[1]) + " ")
        elif self.table is None:
            super().handle_starttag(tag, attrs)
        elif tag == "caption":
            self.in_caption = True
        elif tag == "tr":
            self.table.rows.append([])
        elif tag in ("td", "th"):
            self.cell = []

    def handle_endtag(self, tag):
        if self.table is None:
            super().handle_endtag(tag)
        elif tag == "caption":
            self.in_caption = False
        elif tag in ("td", "th") and self.cell is not None:
            self.table.rows[-1].append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "table":
            t = self.table
            t.header, t.rows = t.rows[0], t.rows[1:]
            self.parts.append("\n" + serialize(t, self.style) + "\n")
            self.table = None

    def handle_data(self, data):
        if self.table is None:
            super().handle_data(data)
        elif self.in_caption:
            self.table.caption += data.strip()
        elif self.cell is not None:
            self.cell.append(data)


def read_html(path: Path, config: ReadConfig) -> Doc:
    if not config.html_tables:  # 1부 그대로(표 칸이 붙는다)
        base = pipeline._read_html(path)
        meta = {"format": "html", **meta_from_text(base.text)}
        return Doc(base.id, base.title, base.text, meta)
    parser = _HtmlParser(config.tables)
    parser.feed(path.read_text("utf-8"))
    text = parser.text()
    m = parser.meta
    meta = {"format": "html", "kind": m.get("kind", ""),
            **meta_from_text(text)}
    return Doc(m["doc-id"], m["doc-title"], text, meta)


# ---- 표를 글로 펴는 세 방법

def serialize(table: Table, style: str) -> str:
    if style == "rows":
        return rows_text(table)
    if style == "markdown":
        return markdown_table(table)
    return html_table(table)


def rows_text(table: Table) -> str:
    """(가) 행마다 문장: '여울 정기예금: 기간·구간 6개월, 기본금리 …'.
    빈 칸은 건너뛴다(열 이름이 붙어 있어 칸이 당겨지지 않는다)."""
    lines = [table.caption] if table.caption else []
    for row in table.rows:
        pairs = [f"{h} {c}" for h, c in zip(table.header[1:], row[1:])
                 if c]
        lines.append(f"- {row[0]}: " + ", ".join(pairs))
    return "\n".join(lines)


def markdown_table(table: Table) -> str:
    """(나) Markdown 표(머리 행 포함)."""
    def line(cells):
        return "| " + " | ".join(cells) + " |"
    lines = [table.caption] if table.caption else []
    lines += [line(table.header), line(["---"] * len(table.header))]
    lines += [line(row) for row in table.rows]
    return "\n".join(lines)


def html_table(table: Table) -> str:
    """(다) HTML 표 한 덩어리(머리 행은 <th>)."""
    def line(tag, cells):
        inner = "".join(f"<{tag}>{escape(c)}</{tag}>" for c in cells)
        return f"<tr>{inner}</tr>"
    lines = ["<table>"]
    if table.caption:
        lines.append(f"<caption>{escape(table.caption)}</caption>")
    lines.append(line("th", table.header))
    lines += [line("td", row) for row in table.rows]
    return "\n".join(lines + ["</table>"])


# ---- PDF

def read_pdf(path: Path, config: ReadConfig, page_tables: dict) -> Doc:
    info = PdfReader(path).metadata  # 제목·문서 id는 문서 정보에 있다
    keys = dict(p.strip().split("=", 1)
                for p in info.get("/Keywords", "").split(";") if "=" in p)
    doc_id, title = keys["doc-id"], info.get("/Title", "")
    if config.pdf == "plumber":
        pages = plumber_pages(path, doc_id, config.tables, page_tables)
    else:
        pages = pypdf_pages(path, config.pdf)
    meta = {"format": "pdf", "kind": keys.get("kind", ""),
            **meta_from_text("\n".join(pages))}
    if config.clean:
        pages = [clean_page(p, meta.get("number", "")) for p in pages]
    starts, text = [], ""
    for page in pages:  # 쪽 사이는 빈 줄 하나
        text += "\n\n" if text else ""
        starts.append(len(text))
        text += page.strip()
    return Doc(doc_id, title, text, meta | {"page_starts": starts})


def pypdf_pages(path: Path, mode: str) -> list[str]:
    """basic: 그린 순서대로, layout: 위치대로(열을 공백으로 맞춤)."""
    reader = PdfReader(path)
    if mode == "layout":
        return [p.extract_text(extraction_mode="layout")
                for p in reader.pages]
    return [p.extract_text() for p in reader.pages]


def clean_page(text: str, number: str) -> str:
    """머리글(문서 번호로 끝나는 맨 윗줄)·쪽 번호 줄·빈 줄을 지운다."""
    lines = [ln.rstrip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln.strip()]
    if lines and number and lines[0].endswith(number) \
            and ":" not in lines[0]:
        lines = lines[1:]
    lines = [ln for ln in lines if not PAGE_NUMBER.match(ln.strip())]
    return "\n".join(lines)


# ---- pdfplumber: 선으로 그은 표를 칸으로 찾고, 표 밖 글과 차례대로

def plumber_pages(path: Path, doc_id: str, style: str,
                  page_tables: dict) -> list[str]:
    pages, last = [], None
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            blocks = page_blocks(page)
            tables = [b for b in blocks if isinstance(b, Table)]
            for n, table in enumerate(tables):
                last = continue_table(table, last, n == 0)
            image = page_tables.get((doc_id, number))
            pages.append(join_blocks(blocks, style, image))
    return pages


def page_blocks(page) -> list:
    """쪽을 위에서부터 [글, 표, 글, …]로. 표 바로 위 '표 N.' 줄은
    그 표의 제목으로 옮긴다."""
    found = sorted(page.find_tables(), key=lambda t: t.bbox[1])
    blocks, top = [], 0
    for t in found:
        x0, t_top, x1, bottom = t.bbox
        text = crop_text(page, top, t_top)
        caption = ""
        lines = text.splitlines()
        if lines and re.match(r"표 \d+\.", lines[-1]):
            caption, text = lines[-1], "\n".join(lines[:-1])
        blocks += [text, make_table(t.extract(), caption)]
        top = bottom
    blocks.append(crop_text(page, top, page.height))
    return [b for b in blocks if b]


def crop_text(page, top: float, bottom: float) -> str:
    if bottom - top < 1:
        return ""
    area = page.crop((0, top, page.width, bottom))
    return area.extract_text() or ""


def make_table(cells: list[list], caption: str) -> Table:
    """합친 칸(None)은 위 칸 값으로 채우고, 칸 안 줄바꿈은 공백으로."""
    rows = []
    for raw in cells:
        row = []
        for n, cell in enumerate(raw):
            if cell is None and rows:
                cell = rows[-1][n]  # 세로 병합 가정(가로 병합도 None)
            row.append(" ".join((cell or "").split()))
        rows.append(row)
    return Table(caption, rows[0], rows[1:]) if rows else Table("", [], [])


def continue_table(table: Table, last: Table | None,
                   first_on_page: bool) -> Table:
    """쪽을 넘어 이어진 표: 머리 행을 다시 달고 빈 첫 칸을 채운다."""
    if last is None or not first_on_page \
            or len(table.header) != len(last.header):
        return table
    if table.header == last.header:  # 머리 행을 다시 그린 표
        table.caption = table.caption or f"{last.caption} (이어서)"
        return table
    if table.header[0]:  # 첫 칸이 차 있으면 새 표
        return table
    first = table.header  # 머리 행 자리에 온 것은 사실 첫 데이터 행
    first[0] = last.rows[-1][0] if last.rows else ""
    table.caption = table.caption or f"{last.caption} (이어서)"
    table.header, table.rows = list(last.header), [first] + table.rows
    return table


def join_blocks(blocks: list, style: str, image: str | None) -> str:
    """표는 고른 방법으로 펴고, 그림으로 옮긴 표가 있으면 그것을 쓴다."""
    parts, used = [], False
    for b in blocks:
        if not isinstance(b, Table):
            parts.append(b)
        elif image is None:
            parts.append(serialize(b, style))
        elif not used:  # 그 쪽의 표 전부를 그림에서 옮긴 글 하나로
            parts.append(image.strip())
            used = True
    return "\n".join(parts)
