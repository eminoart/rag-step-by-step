"""가장 단순한 RAG 기준선 v0(2장). 3단계 시점: 읽기와 청크까지.

읽기 → 청크 → 임베딩 → 검색 → 답. 단계마다 함수 하나다.
뒤 장은 이 함수들을 하나씩 갈아 끼우며 점수를 비교한다.
"""

from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    chunk_size: int = 500  # 글자 수
    chunk_overlap: int = 100  # 앞 청크와 겹치는 글자 수
    top_k: int = 5  # 답에 넣을 청크 수


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    start: int  # 문서 text 안 위치: text[start:end]
    end: int
    text: str


def read_docs(folder: Path) -> list[Doc]:
    """폴더의 .md·.html을 읽는다. 메타데이터는 본문에서 뺀다."""
    docs = []
    for path in sorted(folder.iterdir()):
        if path.suffix == ".md":
            docs.append(_read_markdown(path))
        elif path.suffix == ".html":
            docs.append(_read_html(path))
    return docs


def split_chunks(docs: list[Doc], config: PipelineConfig) -> list[Chunk]:
    """글자 수로 자른다. 다음 청크는 겹침만큼 앞에서 시작한다."""
    step = config.chunk_size - config.chunk_overlap
    chunks = []
    for doc in docs:
        for start in range(0, len(doc.text), step):
            end = min(start + config.chunk_size, len(doc.text))
            chunks.append(Chunk(doc.id, start, end, doc.text[start:end]))
            if end == len(doc.text):
                break
    return chunks


# ---- 읽기 도우미: 문서 형식마다 하나

def _read_markdown(path: Path) -> Doc:
    """맨 위 --- 사이의 머리말(key: value)을 떼어 낸다."""
    text = path.read_text("utf-8")
    meta = {}
    if text.startswith("---\n"):
        head, text = text[4:].split("\n---\n", 1)
        for line in head.splitlines():
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip()
    return Doc(meta["id"], meta["title"], text.strip())


BLOCK_TAGS = {"p", "li", "h1", "h2", "h3", "div", "nav", "main",
              "header", "footer", "section", "br", "tr"}


class _TextParser(HTMLParser):
    """HTML에서 글자만 모으고, <meta name=… content=…>를 따로 둔다."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.meta: dict[str, str] = {}
        self.skip = 0  # <head>·<script>·<style> 안이면 1 이상

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and "name" in attrs:
            self.meta[attrs["name"]] = attrs.get("content", "")
        if tag in ("head", "script", "style"):
            self.skip += 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")  # 문단이 바뀌면 줄을 바꾼다

    def handle_endtag(self, tag):
        if tag in ("head", "script", "style"):
            self.skip -= 1
        elif tag in BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def text(self) -> str:
        lines = "".join(self.parts).splitlines()
        return "\n".join(line.strip() for line in lines if line.strip())


def _read_html(path: Path) -> Doc:
    parser = _TextParser()
    parser.feed(path.read_text("utf-8"))
    meta = parser.meta
    return Doc(meta["doc-id"], meta["doc-title"], parser.text())
