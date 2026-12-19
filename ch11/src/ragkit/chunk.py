"""청크 나누기 네 방식(7장)과 청크에 붙는 메타데이터.

  fixed      고정 길이: 글자 수로 자르고 겹침만큼 앞에서 다시(1부와 같음)
  sentence   문장: 문장 끝에서만 자르고, 최대 길이까지 문장을 담는다
  structure  조항 구조: 제N조·[별표]·표 N.·절 번호·md 제목에서 자르고
             최대 길이까지 합친다. 너무 길면 줄 단위로 나눠 머리를 반복
  semantic   의미 경계: 이웃 문장 임베딩 유사도가 하위 백분위인 곳에서
청크마다 메타데이터(문서 번호·버전·시행일·상태·형식)와 조항·쪽을 붙인다.
"""

import re
from dataclasses import dataclass, field
from itertools import groupby

import numpy as np

from ragkit import pipeline
from ragkit.llm import LLM
from ragkit.parse import Doc
from ragkit.search import normalize

METHODS = ("fixed", "sentence", "structure", "semantic")
DOC_FIELDS = ("number", "version", "effective", "status", "format")
# 조·항 머리: md 제목, 제N조, [별표 N], 표 N., PDF 절 번호(1. 상품 개요)
HEADING = re.compile(
    r"^(#{1,3} .+|제\d+조.*|\[별표 \d+\].*|표 \d+\..*|\d+\. [^.]{1,30})$",
    re.M)
# 문장 끝: 숫자 아닌 글자 뒤 .?! + 공백('표 1.'·'1. 상품'은 자르지 않음)
SENTENCE_END = re.compile(r"(?<=[^\d\s][.?!])[ \t]+|\n")
BATCH_SIZE = 50


@dataclass(frozen=True)
class Chunk(pipeline.Chunk):
    """1부 Chunk(doc_id·start·end·text) + 메타데이터."""

    meta: dict = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class ChunkConfig:
    method: str = "fixed"
    size: int = 500  # 최대 글자 수
    overlap: int = 100  # fixed·sentence만 쓴다
    percentile: int = 10  # semantic: 이 백분위보다 낮은 곳에서 자름

    def name(self) -> str:
        if self.method in ("fixed", "sentence"):
            return f"{self.method}-{self.size}/{self.overlap}"
        return f"{self.method}-{self.size}"


def split(docs: list[Doc], config: ChunkConfig,
          llm: LLM | None = None) -> list[Chunk]:
    """문서마다 고른 방식으로 자른다. semantic은 llm이 필요하다."""
    if config.method not in METHODS:
        raise ValueError(f"method는 {', '.join(METHODS)} 중 하나")
    cuts = semantic_cuts(docs, config, llm) \
        if config.method == "semantic" else {}
    chunks = []
    for doc in docs:
        if config.method == "fixed":
            spans = fixed_spans(doc.text, config)
        elif config.method == "sentence":
            spans = sentence_spans(doc.text, config)
        elif config.method == "structure":
            spans = structure_spans(doc.text, config.size)
        else:
            spans = packed(sentences(doc.text), config.size, 0,
                           cuts[doc.id])
        chunks += [make_chunk(doc, *span) for span in spans]
    return chunks


# ---- 메타데이터

def section_at(text: str, start: int, end: int) -> str:
    """청크가 속한 조항·표: 시작 앞 마지막 머리, 없으면 안의 첫 머리."""
    heads = list(HEADING.finditer(text))
    before = [m for m in heads if m.start() <= start]
    inside = [m for m in heads if start < m.start() < end]
    found = before[-1] if before else (inside[0] if inside else None)
    return found.group(0).lstrip("# ").strip() if found else ""


def page_at(doc: Doc, start: int) -> int | None:
    """PDF면 청크가 시작하는 쪽(1부터)."""
    starts = doc.meta.get("page_starts")
    if not starts:
        return None
    return sum(s <= start for s in starts)


def make_chunk(doc: Doc, start: int, end: int,
               prefix: str = "") -> Chunk:
    meta = {k: doc.meta[k] for k in DOC_FIELDS if k in doc.meta}
    meta["section"] = section_at(doc.text, start, end)
    if page_at(doc, start):
        meta["page"] = page_at(doc, start)
    text = prefix + doc.text[start:end]
    return Chunk(doc.id, start, end, text, meta)


def cite_label(chunk: Chunk) -> str:
    """답 인용에 보일 이름: 'PDS-02 · 표 2. 기간별 기본금리 · 1쪽'."""
    m = chunk.meta
    parts = [m.get("number") or chunk.doc_id]
    if m.get("version"):
        parts.append(m["version"])
    if m.get("section"):
        parts.append(m["section"][:24])
    if m.get("page"):
        parts.append(f"{m['page']}쪽")
    return " · ".join(parts)


# ---- 고정 길이와 문장

def fixed_spans(text: str, config: ChunkConfig) -> list[tuple]:
    step = config.size - config.overlap
    spans = []
    for start in range(0, len(text), step):
        end = min(start + config.size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
    return spans


def sentences(text: str) -> list[tuple[int, int]]:
    """문장(또는 줄)마다 (시작, 끝). 빈 조각은 뺀다."""
    spans, start = [], 0
    for mark in SENTENCE_END.finditer(text):
        if text[start:mark.start()].strip():
            spans.append((start, mark.start()))
        start = mark.end()
    if text[start:].strip():
        spans.append((start, len(text)))
    return spans


def packed(spans: list[tuple], size: int, overlap: int,
           cuts: set[int] = frozenset()) -> list[tuple]:
    """문장을 size까지 담는다. cuts에 든 문장 번호 앞에서는 꼭 자른다.
    overlap이 있으면 앞 청크 끝 문장들(overlap 글자 이하)부터 다시."""
    chunks, first = [], 0
    while first < len(spans):
        last = first
        while last + 1 < len(spans) and last + 1 not in cuts and \
                spans[last + 1][1] - spans[first][0] <= size:
            last += 1
        start, end = spans[first][0], spans[last][1]
        if end - start > size:  # 문장 하나가 size보다 길다
            chunks += [(s, min(s + size, end))
                       for s in range(start, end, size)]
        else:
            chunks.append((start, end))
        if last == len(spans) - 1:  # 끝까지 담았다
            break
        nxt = last + 1
        while overlap and nxt - 1 > first and \
                end - spans[nxt - 1][0] <= overlap:
            nxt -= 1
        first = max(nxt, first + 1)
    return chunks


def sentence_spans(text: str, config: ChunkConfig) -> list[tuple]:
    return packed(sentences(text), config.size, config.overlap)


# ---- 조항 구조

def units(text: str) -> list[tuple[int, int, str]]:
    """머리에서 머리까지 한 덩어리: (시작, 끝, 머리 줄)."""
    marks = [m for m in HEADING.finditer(text)]
    starts = [0] + [m.start() for m in marks]
    heads = [""] + [m.group(0).lstrip("# ").strip() for m in marks]
    ends = starts[1:] + [len(text)]
    return [(s, e, h) for s, e, h in zip(starts, ends, heads)
            if text[s:e].strip()]


def structure_spans(text: str, size: int) -> list[tuple]:
    """덩어리를 앞에서부터 size까지 합친다(덩어리 중간은 자르지 않음).
    한 덩어리가 size보다 길면 줄 단위로 나누고 머리 줄을 앞에 붙인다."""
    spans: list[tuple] = []
    for start, end, head in units(text):
        if end - start > size:
            spans += split_unit(text, start, end, head, size)
        elif spans and len(spans[-1]) == 2 and \
                end - spans[-1][0] <= size:
            spans[-1] = (spans[-1][0], end)  # 앞 덩어리와 합침
        else:
            spans.append((start, end))
    return spans


def split_unit(text: str, start: int, end: int, head: str,
               size: int) -> list[tuple]:
    """긴 덩어리를 줄 단위로: (시작, 끝, 머리 줄). 첫 조각은 머리 포함."""
    lines = [(start + s, start + e) for s, e in sentences(text[start:end])]
    prefix = head + "\n" if head else ""
    pieces = packed(lines, size - len(prefix), 0)
    first = pieces[0]
    return [(first[0], first[1], "")] + [
        (s, e, prefix) for s, e in pieces[1:]]


# ---- 의미 경계

def semantic_cuts(docs: list[Doc], config: ChunkConfig,
                  llm: LLM) -> dict[str, set[int]]:
    """이웃 문장 유사도가 전체의 하위 percentile%인 자리(문장 번호)."""
    if llm is None:
        raise ValueError("semantic은 문장 임베딩을 위해 llm이 필요하다")
    sims = {}
    for doc in docs:
        texts = [doc.text[s:e] for s, e in sentences(doc.text)]
        vectors = embed_by_doc(llm, texts)
        sims[doc.id] = np.sum(vectors[1:] * vectors[:-1], axis=1)
    every = np.concatenate([s for s in sims.values() if len(s)])
    line = np.percentile(every, config.percentile)
    return {d: {n + 1 for n, s in enumerate(v) if s < line}
            for d, v in sims.items()}


def embed_by_doc(llm: LLM, texts: list[str]) -> np.ndarray:
    """한 문서의 글들을 50개씩(문서마다 따로 보내 캐시를 나눠 쓴다)."""
    vectors = []
    for i in range(0, len(texts), BATCH_SIZE):
        part = texts[i:i + BATCH_SIZE]
        vectors += llm.embed(part, task="document").vectors
    return normalize(np.array(vectors, dtype=np.float32))


def embed_chunks(llm: LLM, chunks: list[Chunk]) -> np.ndarray:
    """문서마다 묶어 임베딩(다른 실험과 같은 문서 청크는 캐시에서).
    청크는 split이 낸 차례(문서별로 붙어 있음)라고 본다."""
    groups = groupby(chunks, key=lambda c: c.doc_id)
    rows = [embed_by_doc(llm, [c.text for c in group])
            for _, group in groups]
    return np.concatenate(rows)
