"""12장 권한 필터: 공개 범위 규칙, 버전 필터와 AND, 새는 청크 0개.

실습 명령(labs.permission) 재생은 test_ch12_labs.py에 있다(캐시 필요)."""

import numpy as np

from ragkit.access import (
    DEV, OPS, PRIVATE, PUBLIC, allowed, group_of, payload_of,
)
from ragkit.chunk import Chunk
from ragkit.index.base import MISSING, Filter, narrowed
from ragkit.index.faiss_store import FaissFlat, FaissIVF
from ragkit.index.flat import FlatIndex
from ragkit.index.qdrant_store import QdrantStore
from ragkit.labs.techdocs import Corpus
from ragkit.search import normalize

FOLDERS = ["concepts", "tasks", "reference", "contribute"]


def fake_chunks(n: int) -> list[Chunk]:
    """버전 둘 × 폴더 넷을 돌아가며 붙인 가짜 청크."""
    chunks = []
    for i in range(n):
        version = "v1.35" if i % 2 else "v1.36"
        doc_id = f"{version}/{FOLDERS[i // 2 % 4]}/page{i}"
        meta = {"version": version,
                "status": "superseded" if i % 2 else "current"}
        chunks.append(Chunk(doc_id, 0, 1, "글", meta))
    return chunks


def permitted(corpus, version, groups):
    """버전 필터 AND 권한(labs/permission.py의 사전 필터와 같음)."""
    keep = corpus.keep(version)
    return narrowed(keep, allowed(corpus.chunks, groups), groups)


def random_vectors(n: int, dim: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    return normalize(rng.standard_normal((n, dim)).astype(np.float32))


def test_group_of_rule():
    assert group_of("v1.36/concepts/workloads/pods/_index") == PUBLIC
    assert group_of("v1.35/tasks/debug/_index") == OPS
    assert group_of("v1.36/reference/glossary/pod") == DEV
    assert group_of("v1.36/_index") == PUBLIC
    assert group_of("v1.36/blog/new") == PRIVATE  # 모르면 막는다


def test_narrowed_is_and_of_version_and_permission():
    keep = Filter(np.array([True, True, False, False]), "v1.36", "v1.36")
    allowed = np.array([True, False, True, False])
    both = narrowed(keep, allowed, frozenset({PUBLIC}))
    assert both.mask.tolist() == [True, False, False, False]
    assert (both.version, both.name) == ("v1.36", "v1.36")
    assert both.groups == frozenset({PUBLIC})
    assert keep.groups is None  # 원래 버전 필터는 그대로


def test_version_filter_and_permission():
    chunks = fake_chunks(16)
    corpus = Corpus([], chunks, random_vectors(16))
    plain = corpus.keep("v1.36")
    both = permitted(corpus, "v1.36", frozenset({PUBLIC}))
    for i, c in enumerate(chunks):
        expect = (c.meta["version"] == "v1.36"
                  and group_of(c.doc_id) == PUBLIC)
        assert both.mask[i] == expect
    assert 0 < both.mask.sum() < plain.mask.sum()


def test_pre_filter_never_leaks():
    chunks = fake_chunks(400)
    x, q = random_vectors(400), random_vectors(30, seed=1)
    corpus = Corpus([], chunks, x)
    groups = frozenset({PUBLIC, OPS})
    keep = permitted(corpus, None, groups)  # 최신 버전 AND 권한
    ivf = FaissIVF(nlist=8, nprobe=8)
    for index in (FlatIndex(), FaissFlat(), ivf):
        index.add(x)
        ids, _ = index.search(q, 10, keep)
        found = ids[ids >= 0]
        assert len(found) == 30 * 10  # 남은 청크가 많아 10개를 채움
        assert all(group_of(chunks[i].doc_id) in groups for i in found)
        assert keep.mask[found].all()


def test_no_permission_returns_nothing():
    chunks = fake_chunks(100)
    x, q = random_vectors(100), random_vectors(5, seed=1)
    keep = permitted(Corpus([], chunks, x), None, frozenset())
    for index in (FlatIndex(), FaissFlat()):
        index.add(x)
        ids, _ = index.search(q, 5, keep)
        assert (ids == MISSING).all()


def test_qdrant_group_payload_equals_flat():
    chunks = fake_chunks(200)
    x, q = random_vectors(200), random_vectors(10, seed=1)
    corpus = Corpus([], chunks, x)
    store = QdrantStore(payloads=[payload_of(c) for c in chunks])
    store.add(x)
    flat = FlatIndex()
    flat.add(x)
    for groups in (frozenset({PUBLIC}), frozenset({PUBLIC, DEV})):
        for version in (None, "v1.35"):
            keep = permitted(corpus, version, groups)
            a = store.search(q, 10, keep)[0]
            assert np.array_equal(a, flat.search(q, 10, keep)[0])
    nobody = permitted(corpus, None, frozenset())
    assert (store.search(q, 10, nobody)[0] == MISSING).all()
