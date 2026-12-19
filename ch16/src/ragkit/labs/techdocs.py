"""12장 실습이 같이 쓰는 준비: 3부 문서, 평가 세트, 버전 필터, 실험 칸.

3부 데이터는 쿠버네티스 한국어 문서 두 버전(v1.35·v1.36, CC BY 4.0,
data/k8s-ko/README.md). 청크는 2부 최종과 같은 규칙(structure-500:
Markdown 제목에서 자르고 500자까지 합침), 임베딩도 같다
(gemini-embedding-2 3,072차원). 인덱스 실험은 앞 768개만 쓴다.

실험 칸
  ① 2부 최종 그대로: 같은 문서 번호면 최신 버전만 검색(7장 ⑤)
  ② + 버전 필터: 질문에 버전(v1.35·1.36 등)이 있으면 그 버전만, 없으면 ①
캐시: 임베딩 ch12-embed(.jsonl.gz), 답 ch12-answers, 채점 ch12-judge.
"""

import hashlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ragkit.chunk import ChunkConfig, embed_chunks, split
from ragkit.cost import CostLog
from ragkit.eval.evalset import (
    EVALSET_DIR, DocsChangedError, EvalItem, FrozenChangedError,
    check_docs, load_evalset,
)
from ragkit.eval.harness import question_matrix
from ragkit.hugo import read_k8s
from ragkit.index.base import LATEST, Filter
from ragkit.index.flat import FlatIndex
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.fintech import Recipe, Run, costs
from ragkit.pipeline import Hit
from ragkit.search import normalize

K8S_DIR = Path("data/k8s-ko")
NAME = "techdocs-v1"
EMBED_CACHE = "ch12-embed"
ANSWER_CACHE = "ch12-answers"
JUDGE_CACHE = "ch12-judge"
VECTOR_FILE = Path("index/ch12-vectors.npy")  # 커밋 안 함(캐시로 다시)
CHUNKS = ChunkConfig("structure")  # 2부 최종과 같은 structure-500
VERSIONS = ("v1.35", "v1.36")
K = 5  # 답에 넣는 청크 수(앞 부와 같음)
K_RUN = 10  # 검색 지표는 상위 10개(MRR@10)
# 질문 속 버전: 'v1.35', '1.36 버전', '버전1.35', '1.35.2에서'(패치는
# 그 버전으로), 문장 끝 '1.36.'. '1.36GB'·'1.5배'처럼 단위가 붙으면 뺀다
VERSION_IN_TEXT = re.compile(
    r"(?<![0-9A-Za-z.])[vV]?(1\.\d{1,2})(?:\.\d+)?"  # 앞: 숫자·영문 아님
    r"(?!\.?\d)"  # 뒤: 숫자가 더 붙지 않음
    r"(?!\s?(?:[KMGT]i?B|ms)(?![A-Za-z]))(?![배%초])")  # 단위 아님


def version_of(question: str) -> str | None:
    """질문에 이 문서 묶음의 버전이 있으면 'v1.35'처럼, 없으면 None."""
    for found in VERSION_IN_TEXT.finditer(question):
        version = "v" + found.group(1)
        if version in VERSIONS:
            return version
    return None


# ---- 문서·청크·벡터

@dataclass
class Corpus:
    docs: list
    chunks: list
    vectors: np.ndarray  # 3,072차원, 길이 1
    filters: dict = field(default_factory=dict)

    def keep(self, version: str | None) -> Filter:
        """버전이 있으면 그 버전, 없으면 최신 버전만(2부 '최신 버전만' 규칙)."""
        name = version or LATEST
        if name not in self.filters:
            if version:
                mask = [c.meta["version"] == version for c in self.chunks]
            else:
                mask = [c.meta["status"] != "superseded"
                        for c in self.chunks]
            self.filters[name] = Filter(np.array(mask), version, name)
        return self.filters[name]

    def cut(self, dim: int) -> np.ndarray:
        """앞 dim개만 쓰고 길이를 다시 1로(3장 방식, 추가 비용 0)."""
        return normalize(self.vectors[:, :dim])


def read_docs() -> list:
    if not K8S_DIR.is_dir():
        sys.exit(f"문서 폴더가 없습니다: {K8S_DIR}\n  프로젝트 폴더에서 "
                 "실행하거나 scripts/fetch_k8s_docs.py로 받으세요.")
    return read_k8s(K8S_DIR, VERSIONS)


def embed_llm(log: CostLog):
    return cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)


def chunk_hash(chunks: list) -> str:
    text = "\n".join(f"{c.doc_id}:{c.start}:{c.end}" for c in chunks)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_corpus(log: CostLog) -> Corpus:
    """문서 → 청크 → 벡터. 벡터는 index/에 저장해 두고 다시 쓴다
    (청크가 바뀌면 캐시에서 다시 만든다)."""
    docs = read_docs()
    chunks = split(docs, CHUNKS)
    vectors = saved_vectors(chunks)
    if vectors is None:
        with friendly_errors():
            vectors = embed_chunks(embed_llm(log), chunks)
        VECTOR_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.save(VECTOR_FILE, vectors)
        VECTOR_FILE.with_suffix(".txt").write_text(chunk_hash(chunks))
    return Corpus(docs, chunks, vectors)


def saved_vectors(chunks: list) -> np.ndarray | None:
    tag = VECTOR_FILE.with_suffix(".txt")
    if not (VECTOR_FILE.exists() and tag.exists()):
        return None
    if tag.read_text() != chunk_hash(chunks):
        return None
    return np.load(VECTOR_FILE)


# ---- 평가 세트

def default_evalset() -> str:
    """동결본이 있으면 동결본, 없으면 사람 검토 전 초안."""
    if (EVALSET_DIR / f"{NAME}.jsonl").exists():
        return NAME
    return f"{NAME}-draft"


def open_techdocs(docs: list, name: str | None = None):
    name = name or default_evalset()
    try:
        items, meta = load_evalset(name)
        check_docs(items, meta, docs)
    except FileNotFoundError:
        sys.exit(f"평가 세트를 찾지 못했습니다: {EVALSET_DIR}/{name}.jsonl"
                 "\n  labs.make_techdocs_evalset으로 먼저 만드세요.")
    except (FrozenChangedError, DocsChangedError) as e:
        sys.exit(str(e))
    return items, meta


def question_vectors(log: CostLog, items: list[EvalItem]) -> np.ndarray:
    with friendly_errors():
        return question_matrix(embed_llm(log), items)


# ---- 실험 칸: 인덱스 하나로 평가 세트 전체를 검색

@dataclass
class Setup:
    corpus: Corpus
    items: list[EvalItem]
    queries: np.ndarray  # 3,072차원, 길이 1
    meta: dict
    log: CostLog


def prepare(name: str | None = None) -> Setup:
    log = costs()
    corpus = load_corpus(log)
    items, meta = open_techdocs(corpus.docs, name)
    return Setup(corpus, items, question_vectors(log, items), meta, log)


def evalset_line(setup: Setup) -> str:
    """점수를 낸 평가 세트 이름(동결 전이면 -draft가 붙는다)."""
    return (f"[평가 세트] {setup.meta['name']}: "
            f"{len(setup.items)}문항(점수는 이 세트 기준)")


def keep_for(setup: Setup, question: str, use_filter: bool) -> Filter:
    version = version_of(question) if use_filter else None
    return setup.corpus.keep(version)


def index_run(setup: Setup, index, name: str, dim: int | None = None,
              use_filter: bool = True) -> Run:
    """index(이미 add한 것)로 문항마다 상위 10개. dim이면 질문도 자른다."""
    queries = setup.queries if dim is None else \
        normalize(setup.queries[:, :dim])
    chunks, ranked = setup.corpus.chunks, {}
    for item, query in zip(setup.items, queries):
        keep = keep_for(setup, item.question, use_filter)
        ids, scores = index.search(query, K_RUN, keep)
        ranked[item.id] = [Hit(chunks[i], float(s))
                           for i, s in zip(ids[0], scores[0]) if i >= 0]
    docs = {d.id: d for d in setup.corpus.docs}
    vectors = setup.corpus.vectors if dim is None else \
        setup.corpus.cut(dim)
    return Run(Recipe(name, None), setup.items, docs, chunks, vectors,
               ranked, setup.log)


def flat_run(setup: Setup, name: str, use_filter: bool,
             dim: int | None = None) -> Run:
    flat = FlatIndex()
    vectors = setup.corpus.vectors if dim is None else \
        setup.corpus.cut(dim)
    flat.add(vectors)
    return index_run(setup, flat, name, dim, use_filter)


def tagged_ids(items: list[EvalItem], version: str | None) -> set[str]:
    """버전 지정 태그로 문항 고르기. version='-'이면 버전 없는 문항."""
    if version == "-":
        return {i.id for i in items if not i.tags.get("version")}
    return {i.id for i in items if i.tags.get("version") == version}
