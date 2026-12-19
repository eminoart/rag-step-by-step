"""문서 파싱(7장) 1단계: PDF를 pypdf로 글만 뽑는다(표는 아직 그대로).

1부 read_docs(pipeline.py)는 .md·.html만 읽는다. 여기서는 PDF도 읽고
메타데이터(문서 번호·버전·시행일·상태)를 Doc.meta에 둔다.
  pdf     None(읽지 않음, 1부) · basic · layout(pypdf)
  clean   PDF 머리글·쪽 번호 줄 지우기
표를 칸으로 찾아 글로 직렬화하는 일은 다음 단계(pdfplumber)에서 더한다.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from ragkit import pipeline

PDF_MODES = (None, "basic", "layout")
# 본문 머리 줄에서 읽는 메타데이터(md·html·pdf 모두 같은 말을 쓴다)
META_LINES = {"문서 번호": "number", "판": "version", "시행일": "effective",
              "마지막 수정": "updated", "공지일": "notice_date"}
PAGE_NUMBER = re.compile(r"^- \d+ / \d+ -$")


@dataclass(frozen=True)
class Doc(pipeline.Doc):
    """1부 Doc(id·title·text) + 메타데이터."""

    meta: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class ReadConfig:
    pdf: str | None = "basic"
    clean: bool = True


def read_folder(folder: Path,
                config: ReadConfig = ReadConfig()) -> list[Doc]:
    """폴더의 문서를 읽는다(md·html은 1부와 같은 글)."""
    if config.pdf not in PDF_MODES:
        raise ValueError(f"pdf는 {PDF_MODES} 중 하나")
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix == ".md":
            docs.append(read_markdown(path))
        elif path.suffix == ".html":
            docs.append(read_html(path))
        elif path.suffix == ".pdf" and config.pdf:
            docs.append(read_pdf(path, config))
    return mark_versions(docs)


# ---- 메타데이터

def meta_from_text(text: str) -> dict:
    """'- 문서 번호: SPC-02', '시행일: 2026-04-01' 같은 줄을 읽는다."""
    meta = {}
    for line in text.splitlines()[:12]:  # 머리 줄은 맨 위에만 있다
        name, sep, value = line.strip(" -·").partition(":")
        if sep and name.strip() in META_LINES:
            meta[META_LINES[name.strip()]] = value.strip()
    return meta


def mark_versions(docs: list[Doc]) -> list[Doc]:
    """같은 문서 번호가 여럿이면 시행일이 가장 늦은 버전만 current."""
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


def read_html(path: Path) -> Doc:
    base = pipeline._read_html(path)  # 1부 그대로(표 칸이 붙는다)
    meta = {"format": "html", **meta_from_text(base.text)}
    return Doc(base.id, base.title, base.text, meta)


# ---- PDF

def read_pdf(path: Path, config: ReadConfig) -> Doc:
    info = PdfReader(path).metadata  # 제목·문서 id는 메타데이터에 있다
    keys = dict(p.strip().split("=", 1)
                for p in info.get("/Keywords", "").split(";") if "=" in p)
    doc_id, title = keys["doc-id"], info.get("/Title", "")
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
