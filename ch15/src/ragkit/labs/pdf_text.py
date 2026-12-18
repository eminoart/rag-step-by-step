"""PDF 표가 깨지는 모양을 눈으로 본다(7장 실패 장면, 키 불필요).

uv run python -m ragkit.labs.pdf_text                 # rte-01 1쪽
uv run python -m ragkit.labs.pdf_text --page 2
uv run python -m ragkit.labs.pdf_text --check         # 세 방법 검사만

같은 쪽을 pypdf 기본·pypdf layout·pdfplumber 표로 뽑아 나란히 찍고,
'6개월' 줄에 표시를 붙인다. --check는 사실표의 표 근거 81개가 추출 글의
한 줄에 '행 이름과 값'으로 함께 있는지 센다(행이 섞이면 못 찾는다).
"""

import argparse
import re
import tomllib

import pdfplumber

from ragkit import pipeline
from ragkit.facts import contains
from ragkit.labs.fintech import FACTS_FILE, FIN_DIR
from ragkit.parse import (
    PAGE_NUMBER, ReadConfig, page_blocks, pypdf_pages, read_folder,
    rows_text,
)

FILES = {"rte-01": "rates-deposit.pdf", "rte-02": "rates-loan.pdf",
         "rte-03": "fees.pdf"}
MARK = re.compile(r"(?<!\d)6개월")  # 36개월은 빼고
CONFIGS = {
    "1부 read_docs(PDF 안 읽음)": None,
    "pypdf 기본": ReadConfig("basic"),
    "pypdf layout": ReadConfig("layout"),
    "pdfplumber 표 + 행 문장": ReadConfig("plumber"),
}


def show(title: str, text: str) -> None:
    print(f"[{title}]")
    for line in text.splitlines():
        if line.strip():
            mark = "  ◀" if MARK.search(line) else ""
            print("  " + " ".join(line.split()) + mark)


def side_by_side(path, page: int) -> None:
    show("pypdf 기본(그린 순서)", pypdf_pages(path, "basic")[page - 1])
    show("pypdf layout(위치 순서, 공백은 하나로 줄여 찍음)",
         pypdf_pages(path, "layout")[page - 1])
    with pdfplumber.open(path) as pdf:
        p = pdf.pages[page - 1]
        print("[pdfplumber extract_tables(칸 그대로, 합친 칸은 None)]")
        for table in p.extract_tables():
            for row in table:
                print(f"  {row}")
        print("[parse.py: 합친 칸 채우기 → 행 문장]")
        for block in page_blocks(p):
            if not isinstance(block, str):
                for line in rows_text(block).splitlines():
                    print(f"  {line}" + ("  ◀" if MARK.search(line) else ""))


def table_facts() -> list[dict]:
    data = tomllib.loads(FACTS_FILE.read_text("utf-8"))
    return [f | {"doc_id": d["id"]} for d in data["doc"]
            for f in d.get("fact", []) if f.get("table")]


def same_line(doc, fact: dict) -> bool:
    """값과 행 이름(낱말 모두)이 한 줄에 있나."""
    words = fact.get("row", "").split(" · ")
    return any(contains(line, fact["value"]) and all(w in line
                                                     for w in words)
               for line in doc.text.splitlines())


def check() -> None:
    facts = table_facts()
    print(f"[검사] 사실표의 표 근거 {len(facts)}개: 행 이름과 값이 추출 "
          "글의 한 줄에 함께 있나")
    print("| 읽는 법 | 값이 글에 있음 | 행 이름과 같은 줄 |")
    print("|---|---|---|")
    for name, config in CONFIGS.items():
        docs = pipeline.read_docs(FIN_DIR) if config is None \
            else read_folder(FIN_DIR, config)
        by_id = {d.id: d for d in docs}
        found = [f for f in facts if f["doc_id"] in by_id
                 and contains(by_id[f["doc_id"]].text, f["value"])]
        line = [f for f in found if same_line(by_id[f["doc_id"]], f)]
        print(f"| {name} | {len(found)}/{len(facts)} | "
              f"{len(line)}/{len(facts)} |")
    noise()


def noise() -> None:
    """머리글·쪽 번호 줄: 지우기 전과 뒤(pypdf 기본)."""
    raw = read_folder(FIN_DIR, ReadConfig("basic", clean=False))
    clean = read_folder(FIN_DIR, ReadConfig("basic"))

    def count(docs):
        heads = sum(1 for d in docs if d.meta["format"] == "pdf"
                    for ln in d.text.splitlines()
                    if ln.startswith("여울페이 ") and ":" not in ln)
        pages = sum(1 for d in docs for ln in d.text.splitlines()
                    if PAGE_NUMBER.match(ln.strip()))
        return heads, pages
    print("[잡음] PDF 20개의 머리글 줄·쪽 번호 줄: 지우기 전 "
          "{} · {} → 뒤 {} · {}".format(*count(raw), *count(clean)))


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF 표 추출 비교")
    parser.add_argument("--doc", default="rte-01", choices=FILES)
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
        return
    path = FIN_DIR / FILES[args.doc]
    print(f"[문서] {args.doc} {path.name} {args.page}쪽")
    side_by_side(path, args.page)


if __name__ == "__main__":
    main()
