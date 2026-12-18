"""가장 단순한 RAG 기준선 v0(2장, 검색은 3장에서 직접 짠 것으로).

읽기 → 청크 → 임베딩 → 검색 → 답. 단계마다 함수 하나다.
뒤 장은 이 함수들을 하나씩 갈아 끼우며 점수를 비교한다.
"""

from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from ragkit.llm import LLM, EmbedTask, Generation
from ragkit.search import dense_search, normalize

SYSTEM = (
    "당신은 윤슬웍스(가상의 회사) 직원의 질문에 답하는 "
    "사내 규정 도우미입니다. 한국어로 짧게 답합니다."
)
BATCH_SIZE = 50  # 임베딩 요청 한 번에 보내는 청크 수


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


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # 코사인 유사도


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


def embed_texts(
    llm: LLM, texts: list[str], task: EmbedTask
) -> np.ndarray:
    """API가 준 벡터 그대로. 결과는 (글 수, 차원) 행렬."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        vectors += llm.embed(texts[i:i + BATCH_SIZE], task=task).vectors
    if len(vectors) != len(texts):  # 입력을 잘못 묶으면 개수가 줄어든다
        raise ValueError(f"글 {len(texts)}개에 벡터 {len(vectors)}개")
    return np.array(vectors, dtype=np.float32)


def embed_chunks(llm: LLM, chunks: list[Chunk]) -> np.ndarray:
    """청크마다 벡터 하나. 검색이 내적만 하도록 길이를 1로 맞춘다."""
    texts = [c.text for c in chunks]
    return normalize(embed_texts(llm, texts, "document"))


def search(
    llm: LLM, question: str, vectors: np.ndarray,
    chunks: list[Chunk], k: int,
) -> list[Hit]:
    """질문과 코사인 유사도가 높은 청크 k개(vectors는 길이 1)."""
    query = normalize(embed_texts(llm, [question], "query"))[0]
    rows, scores = dense_search(query, vectors, k)
    return [Hit(chunks[i], float(s)) for i, s in zip(rows, scores)]


def answer(llm: LLM, question: str, hits: list[Hit]) -> Generation:
    """찾은 청크를 질문 앞에 붙여 답을 받는다."""
    context = "\n\n".join(
        f"[문서 {n}]\n{hit.chunk.text}" for n, hit in enumerate(hits, 1)
    )
    prompt = (
        "아래 문서를 근거로 답하세요.\n\n"
        f"{context}\n\n[질문]\n{question}"
    )
    return llm.generate(prompt, system=SYSTEM)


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
