"""12장 단위 테스트(키·네트워크 없이): Hugo 읽기, 버전 필터, 인덱스, 규칙."""

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest
from qdrant_client.common import client_warnings

from ragkit.eval.evalset import Evidence
from ragkit.eval.techdocs_set import Candidate, Task, rule_check
from ragkit.eval.techdocs_set import stray_numbers
from ragkit.hugo import read_k8s, render, split_front
from ragkit.index.base import LATEST, MISSING, Filter, best_k, retuned
from ragkit.index.faiss_store import FaissFlat, FaissHNSW, FaissIVF
from ragkit.index.flat import FlatIndex
from ragkit.index.hnsw import HNSWIndex
from ragkit.index.ivf import IVFIndex, kmeans
from ragkit.index.qdrant_store import QdrantStore
from ragkit.labs import index_rules as rules
from ragkit.labs.index_runs import ann_recall, scaled
from ragkit.labs.shards import Sharded
from ragkit.labs.techdocs import version_of
from ragkit.search import normalize

ROOT = Path(__file__).parents[1]


# ---- Hugo 문서 읽기

def test_front_matter_and_shortcodes():
    front, body = split_front(
        '---\ntitle: "초기화 컨테이너"\nweight: 40\n---\n본문\n')
    assert front == {"title": "초기화 컨테이너", "weight": "40"}
    text = render(
        '{{< glossary_tooltip text="파드" term_id="pod" >}}를 본다.\n'
        '{{< note >}}\n주의할 점{{< /note >}}\n'
        '## {{% heading "whatsnext" %}}\n'
        '{{< feature-state for_k8s_version="v1.29" state="stable" >}}\n'
        '현재 {{< skew currentVersion >}}, 이전 '
        '{{< skew currentVersionAddMinor -1 >}}\n'
        '[서비스](/docs/concepts/services/)\n'
        '### 제목 {#an-id}\n<!-- 숨김 -->\n'
        '{{< comment >}}지움{{< /comment >}}', "v1.36", front)
    assert "파드를 본다." in text
    assert "참고: \n주의할 점" in text
    assert "## 다음 내용" in text and "## ## " not in text
    assert "기능 상태: Kubernetes v1.29 [stable]" in text
    assert "현재 1.36, 이전 1.35" in text
    assert "서비스" in text and "/docs/" not in text
    assert "### 제목\n" in text and "{#" not in text
    assert "숨김" not in text and "지움" not in text


def test_read_k8s_two_versions():
    docs = read_k8s(ROOT / "data/k8s-ko")
    by_version = {v: [d for d in docs if d.meta["version"] == v]
                  for v in ("v1.35", "v1.36")}
    assert len(by_version["v1.35"]) == 537
    assert len(by_version["v1.36"]) == 545
    # 두 버전에 같은 경로가 있으면 이전 버전이 superseded
    assert all(d.meta["status"] == "superseded"
               for d in by_version["v1.35"])
    assert all(d.meta["status"] == "current" for d in by_version["v1.36"])
    assert not any("{{<" in d.text for d in docs if "contribute" not in
                   d.id)


def test_fetch_script_matches_data_readme():
    """받기 스크립트의 커밋·해시가 받아 둔 사본·README와 같다."""
    path = ROOT / "scripts/fetch_k8s_docs.py"
    spec = importlib.util.spec_from_file_location("fetch_k8s_docs", path)
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    readme = (ROOT / "data/k8s-ko/README.md").read_text(encoding="utf-8")
    for version, (_, commit, expected) in fetch.RELEASES.items():
        assert commit in readme
        assert fetch.tree_hash(ROOT / "data/k8s-ko" / version) == expected


@pytest.mark.parametrize("question, version", [
    ("v1.35에서 사이드카는?", "v1.35"),
    ("쿠버네티스 1.36 문서 기준으로 알려 줘", "v1.36"),
    ("1.36.4 패치에서는?", "v1.36"),  # 패치 번호는 그 버전으로
    ("릴리스 v1.35.0의 변경점", "v1.35"),
    ("버전1.35 기준", "v1.35"),
    ("이 기능은 1.36.", "v1.36"),  # 문장 끝 마침표
    ("v1.24부터 stable인 기능", None),  # 이 묶음에 없는 버전
    ("파드가 안 떠요", None),
    ("이미지가 1.36GB예요", None),  # 단위가 붙은 숫자
    ("로그가 1.35 GB 넘으면?", None),
    ("응답이 1.35배 느려요", None),
    ("CPU를 1.36% 써요", None),
    ("11.35 버전", None),
])
def test_version_of(question, version):
    assert version_of(question) == version


# ---- 공통 인터페이스

def test_filter_bits_and_ids():
    keep = Filter(np.array([True, False, False, True, False, False,
                            False, False, True]))
    assert keep.ids.tolist() == [0, 3, 8]
    assert keep.bits.tolist() == [0b00001001, 0b00000001]


def test_best_k_pads_missing():
    ids, scores = best_k(np.array([5, 6]), np.array([0.1, 0.9]), 4)
    assert ids.tolist() == [6, 5, MISSING, MISSING]


def clustered(n=2000, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = normalize(rng.standard_normal((20, dim)))
    x = centers[rng.integers(0, 20, n)] + 0.2 * rng.standard_normal(
        (n, dim))
    q = centers[rng.integers(0, 20, 40)] + 0.2 * rng.standard_normal(
        (40, dim))
    return normalize(x), normalize(q)


def recall(index, x, q, keep=None):
    flat = FlatIndex()
    flat.add(x)
    exact = [flat.search(v, 10, keep) for v in q]
    got = np.array([index.search(v, 10, keep)[0][0] for v in q])
    return ann_recall(np.array([e[1][0] for e in exact]), got, x, q)


def test_flat_filter_keeps_only_allowed():
    x, q = clustered()
    keep = Filter(np.arange(len(x)) % 3 == 0)
    flat = FlatIndex()
    flat.add(x)
    ids, _ = flat.search(q, 10, keep)
    assert (ids % 3 == 0).all()


def test_ivf_all_lists_equals_flat_and_fewer_is_approximate():
    x, q = clustered()
    ivf = IVFIndex(nlist=20, nprobe=20)
    ivf.add(x)
    assert recall(ivf, x, q) == 1.0
    assert recall(retuned(ivf, nprobe=1), x, q) < 1.0
    assert retuned(ivf, nprobe=1).name == "IVF 직접(nlist 20, nprobe 1)"
    assert ivf.nprobe == 20  # 사본만 바뀐다


def test_kmeans_same_seed_same_centers(capsys):
    x, _ = clustered(500)
    a, b = kmeans(x, 20, seed=0), kmeans(x, 20, seed=0)
    assert np.array_equal(a, b)
    assert "학습 점 500개로 군집 20개" in capsys.readouterr().out
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)


def test_hnsw_simple_finds_neighbors_and_layers():
    x, q = clustered(1500)
    hnsw = HNSWIndex(M=8, ef_construction=40, ef_search=64)
    hnsw.add(x)
    assert recall(hnsw, x, q) >= 0.9
    assert len(hnsw.links[0]) == len(x)  # 0층에는 모든 점
    assert all(len(v) <= 16 for v in hnsw.links[0].values())  # 2M
    keep = Filter(np.arange(len(x)) % 2 == 0)
    ids, _ = hnsw.search(q, 10, keep)
    assert (ids[ids >= 0] % 2 == 0).all()


def test_faiss_three_kinds():
    x, q = clustered()
    flat = FaissFlat()
    flat.add(x)
    assert recall(flat, x, q) == 1.0
    ivf = FaissIVF(nlist=20, nprobe=20)
    ivf.add(x)
    assert recall(ivf, x, q) == 1.0
    hnsw = FaissHNSW(M=16, ef_search=64)
    hnsw.add(x)
    assert recall(hnsw, x, q) >= 0.9
    keep = Filter(np.arange(len(x)) >= 1000)
    for index in (flat, ivf, hnsw):
        ids, _ = index.search(q, 10, keep)
        assert (ids[ids >= 0] >= 1000).all()


def test_qdrant_local_equals_flat_with_version_filter():
    x, q = clustered(600)
    versions = ["v1.35" if i % 2 else "v1.36" for i in range(len(x))]
    payloads = [{"version": v, "latest": v == "v1.36"} for v in versions]
    store = QdrantStore(payloads=payloads)
    store.add(x)
    flat = FlatIndex()
    flat.add(x)
    by_payload = Filter(np.array([v == "v1.35" for v in versions]),
                        "v1.35")
    latest = Filter(~by_payload.mask, name=LATEST)  # latest = True
    by_ids = Filter(by_payload.mask)  # 버전 이름 없이 번호로
    for keep in (None, by_payload, latest, by_ids):
        a = store.search(q, 10, keep)[0]
        b = flat.search(q, 10, keep)[0]
        assert np.array_equal(a, b)


def test_qdrant_local_warns_hnsw_params_ignored(monkeypatch):
    # qdrant-client는 같은 경고를 프로그램마다 한 번만 낸다
    monkeypatch.setattr(client_warnings, "SEEN_MESSAGES", set())
    x, q = clustered(100)
    store = QdrantStore(hnsw_ef=64)
    store.add(x)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        store.search(q[0], 5)
    assert any("brute-force" in str(w.message) for w in caught)


def test_qdrant_keeps_collection_it_did_not_make():
    x, _ = clustered(50)
    first = QdrantStore()
    first.add(x)
    first.add(x[:20])  # 내가 만든 컬렉션은 다시 만들어도 됨
    assert first.client.count("k8s-ko", exact=True).count == 20
    other = QdrantStore(first.client)  # 같은 서버를 가리키는 다른 객체
    with pytest.raises(RuntimeError, match="이미 있습니다"):
        other.add(x)
    assert first.client.count("k8s-ko", exact=True).count == 20
    QdrantStore(first.client, recreate=True).add(x)
    assert first.client.count("k8s-ko", exact=True).count == 50


def test_sharded_flat_equals_one_index():
    x, q = clustered()
    one, four = FaissFlat(), Sharded(FaissFlat)
    one.add(x)
    four.add(x)
    keep = Filter(np.arange(len(x)) % 2 == 1, name="odd")
    for k in (None, keep):
        assert np.array_equal(one.search(q, 10, k)[0],
                              four.search(q, 10, k)[0])


# ---- 재현율·늘린 벡터

def test_ann_recall_counts_ties_as_found():
    x = normalize(np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32))
    q = np.array([[1.0, 0.0]], dtype=np.float32)
    exact_scores = np.array([[1.0]])
    assert ann_recall(exact_scores, np.array([[1]]), x, q) == 1.0
    assert ann_recall(exact_scores, np.array([[2]]), x, q) == 0.0


def test_scaled_copies_with_noise():
    x, _ = clustered(100)
    big = scaled(x, 250)
    assert big.shape == (250, x.shape[1])
    assert np.allclose(big[:100], x, atol=1e-6)  # 첫 바퀴는 원본
    assert np.allclose(np.linalg.norm(big, axis=1), 1, atol=1e-5)
    cos = np.sum(big[100:200] * x, axis=1)
    assert 0.9 < cos.mean() < 1.0
    assert np.array_equal(big, scaled(x, 250))  # 시드 0


# ---- 판정 규칙(결과 전에 정함)

def cand(name, p95, recall_, up, nbytes):
    return rules.Candidate(name, p95, recall_, {"hit@1": up,
                                                "mrr@10": up}, nbytes)


def test_rules_keep_flat_when_flat_is_fast():
    ann = cand("HNSW", 1.0, 0.99, 0.01, 10)
    assert rules.choose(10.0, [ann]) == rules.FLAT


def test_rules_pick_smallest_passing():
    ok_big = cand("HNSW", 1.0, 0.99, 0.0, 300)
    ok_small = cand("IVF", 5.0, 0.96, 0.02, 200)
    slow = cand("느림", 80.0, 1.0, 0.0, 1)
    lossy = cand("잃음", 1.0, 0.90, 0.0, 1)
    dropped = cand("떨어짐", 1.0, 0.99, -0.01, 1)
    assert rules.checks(slow) == (False, True, True)
    assert rules.checks(lossy) == (True, False, True)
    assert rules.checks(dropped) == (True, True, False)
    picked = rules.choose(70.0, [ok_big, ok_small, slow, lossy, dropped])
    assert picked == "IVF"
    assert rules.choose(70.0, [slow, lossy]) == rules.FLAT


def test_rules_constants_fixed_before_results():
    assert (rules.P95_LIMIT_MS, rules.RECALL_MIN, rules.RECALL_K) == \
        (50.0, 0.95, 10)
    assert rules.METRICS == ("hit@1", "mrr@10")
    assert rules.TARGET == 1_000_000 and rules.DIM == 768


# ---- 평가 세트 규칙 필터

def task(version=None, kind="사실"):
    return Task("k001", kind, "demo", "v1.35/a", "글", version)


def test_rule_check_version_questions():
    c = Candidate(task("v1.35"), "사이드카는 어떻게 동작하나요?", "답")
    rule_check(c, version_of)
    assert c.problem == "판 확인: 질문에 판 없음"
    c = Candidate(task(), "v1.36에서 사이드카는?", "답")
    rule_check(c, version_of)
    assert c.problem == "판 확인: 질문에 판이 들어감"


def test_stray_numbers_ignore_version_names():
    e = Evidence("v1.35/a", 0, 10, "포트 8080을 연다")
    c = Candidate(task("v1.35"), "q", "v1.35에서는 포트 8080을 연다",
                  [e])
    assert stray_numbers(c) == set()
    c.answer = "포트 9090을 연다"
    assert stray_numbers(c) == {"9090을"}
