"""ragkit 문서 ↔ LangChain Document, 그리고 LangChain 분할기.

평가 하네스는 청크의 문서 id와 글자 위치(start·end)로 근거를 맞춘다.
그래서 분할기에 add_start_index=True를 준다. 이것은 청크 내용을
바꾸지 않고 위치만 메타데이터에 적는다(기본값은 False).
"""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ragkit.chunk import DOC_FIELDS, Chunk, ChunkConfig, split
from ragkit.parse import Doc

# 조항 머리 바로 앞 줄바꿈에서 먼저 자른다(chunk.HEADING과 같은 머리).
# (?=…)는 머리를 지우지 않고 다음 조각 앞에 남긴다
HEAD = r"#{1,3} |제\d+조|\[별표 \d+\]|표 \d+\.|\d+\. [^.\n]{1,30}\n"
ARTICLE_SEPARATORS = [rf"\n(?={HEAD})", r"\n\n", r"\n", r" ", r""]


def to_documents(docs: list[Doc]) -> list[Document]:
    """ragkit이 읽은 문서(7장 표 직렬화 결과)를 그대로 Document로."""
    out = []
    for doc in docs:
        meta = {k: doc.meta[k] for k in DOC_FIELDS if k in doc.meta}
        meta |= {"doc_id": doc.id, "title": doc.title}
        out.append(Document(page_content=doc.text, metadata=meta))
    return out


def splitter(size: int, overlap: int,
             separators: str) -> RecursiveCharacterTextSplitter:
    """separators: "기본"이면 LangChain 기본, "조항"이면 머리 먼저."""
    if separators == "기본":
        return RecursiveCharacterTextSplitter(
            chunk_size=size, chunk_overlap=overlap,
            add_start_index=True)
    return RecursiveCharacterTextSplitter(
        separators=ARTICLE_SEPARATORS, is_separator_regex=True,
        chunk_size=size, chunk_overlap=overlap, add_start_index=True)


def split_documents(documents: list[Document], size: int, overlap: int,
                    separators: str) -> list[Document]:
    pieces = splitter(size, overlap, separators).split_documents(documents)
    for piece in pieces:
        start = piece.metadata["start_index"]
        piece.metadata["end_index"] = start + len(piece.page_content)
    return pieces


def ragkit_pieces(docs: list[Doc]) -> list[Document]:
    """진단 칸: ragkit 조항 구조 청크(500)를 그대로 Document로."""
    pieces = []
    for chunk in split(docs, ChunkConfig("structure")):
        meta = dict(chunk.meta)
        meta |= {"doc_id": chunk.doc_id, "start_index": chunk.start,
                 "end_index": chunk.end}
        pieces.append(Document(page_content=chunk.text, metadata=meta))
    titles = {d.id: d.title for d in docs}
    for piece in pieces:
        piece.metadata["title"] = titles[piece.metadata["doc_id"]]
    return pieces


def piece_id(piece: Document) -> str:
    """색인 안 id(차례가 늘 같게): 문서 id:시작 위치."""
    return f"{piece.metadata['doc_id']}:{piece.metadata['start_index']}"


def to_chunk(piece: Document) -> Chunk:
    """하네스가 읽는 ragkit Chunk로(근거 구간 대조용)."""
    m = piece.metadata
    meta = {k: m[k] for k in DOC_FIELDS if k in m}
    return Chunk(m["doc_id"], m["start_index"], m["end_index"],
                 piece.page_content, meta)


def is_latest(piece: Document) -> bool:
    """버전 필터: 상태가 superseded(이전 버전)인 문서의 청크는 뺀다."""
    return piece.metadata.get("status") != "superseded"
