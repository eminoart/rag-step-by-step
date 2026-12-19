"""12장 인덱스 실험이 같이 쓰는 준비: 768차원 칸, 재현율, 지연, 규모.

모든 인덱스 칸은 '② + 버전 필터' 칸 위에서 잰다(같은 버전 필터를 검색
안에서 건다). 차원은 3,072의 앞 768개(index_rules.DIM).
  ANN 재현율@10  지연 측정 질의 묶음(약 500개)마다 전수 상위 10과
                 겹친 비율의 평균(동점은 같은 것으로 셈)
  지연           질의 하나씩 검색 단계만 잰 시간의 p50·p95(ms)
  늘린 규모      실제 768차원 벡터를 복제해 작은 잡음을 더하고 다시
                 길이 1로(지연·메모리만 잰다)
"""

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragkit.eval.bootstrap import paired_diff_ci
from ragkit.index.base import LATEST, Filter
from ragkit.index.flat import FlatIndex
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import metric_values
from ragkit.labs.index_rules import DIM, NOISE, RECALL_K, TIE
from ragkit.labs.techdocs import (
    VERSIONS, Setup, embed_llm, flat_run, index_run, version_of,
)
from ragkit.pipeline import embed_texts
from ragkit.search import normalize

LATENCY_SET = Path("evalsets/techdocs-v1-latency.jsonl")
NPROBES = (1, 4, 16, 64)  # IVF 사다리(편집장 기본값)
HNSW_M = (16, 32)
EFS = (16, 64, 256)
EF_CONSTRUCTION = 40  # FAISS 기본값
SCALE_CACHE = Path("cache/ch12-scale.json")  # 규모별 지연·메모리 기록


def key_of(index) -> str:
    """규모가 달라도 같은 칸을 찾는 이름(nlist는 규모마다 √N이라 뺀다)."""
    if hasattr(index, "nprobe"):
        return f"IVF nprobe {index.nprobe}"
    if hasattr(index, "ef_search"):
        return f"HNSW M {index.M} ef {index.ef_search}"
    return index.name


def nlist_for(n: int) -> int:
    """군집 수 = √N 근처 한 값(편집장 기본값)."""
    return int(round(math.sqrt(n)))


# ---- 지연 측정 질의 묶음

@dataclass
class Probe:
    """지연·재현율용 질의 묶음: 벡터와 질의마다의 버전 필터."""

    queries: np.ndarray  # DIM차원, 길이 1
    keeps: list[Filter]
    full: np.ndarray | None = None  # 3,072차원(전수 3,072 칸만 씀)


def read_latency_set() -> list[dict]:
    lines = LATENCY_SET.read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def probe(setup: Setup) -> Probe:
    """질의 벡터(캐시)를 DIM으로 자르고, 질의마다 버전 필터를 붙인다."""
    rows = read_latency_set()
    texts = [r["question"] for r in rows]
    with friendly_errors():
        vectors = embed_texts(embed_llm(setup.log), texts, "query")
    keeps = [setup.corpus.keep(version_of(q)) for q in texts]
    return Probe(normalize(vectors[:, :DIM]), keeps, normalize(vectors))


# ---- 재현율·지연

def search_all(index, p: Probe, k: int = RECALL_K):
    ids, scores = [], []
    for query, keep in zip(p.queries, p.keeps):
        found = index.search(query, k, keep)
        ids.append(found[0][0])
        scores.append(found[1][0])
    return np.array(ids), np.array(scores)


def ann_recall(exact_scores: np.ndarray, ann_ids: np.ndarray,
               vectors: np.ndarray, queries: np.ndarray) -> float:
    """질의마다: ANN이 낸 k개 중 전수 k번째 점수 이상(동점 포함)인 것의
    비율. 점수는 다시 계산한다(ANN이 낸 점수를 믿지 않음)."""
    rates = []
    for want, got, query in zip(exact_scores, ann_ids, queries):
        got = got[got >= 0]
        line = want[-1] - TIE
        real = vectors[got] @ query if len(got) else np.array([])
        rates.append(float((real >= line).sum()) / len(want))
    return float(np.mean(rates))


def latency_ms(index, p: Probe, k: int = RECALL_K, warm: int = 20):
    """질의 하나씩 검색 시간(ms). 앞 warm개는 데우기로 한 번 더 돈다."""
    for query, keep in list(zip(p.queries, p.keeps))[:warm]:
        index.search(query, k, keep)
    times = []
    for query, keep in zip(p.queries, p.keeps):
        start = time.perf_counter()
        index.search(query, k, keep)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95))


# ---- 평가 세트 칸(③)

def eval_diffs(setup: Setup, base, run) -> dict[str, tuple]:
    """지표별 (후보 평균, 짝 차이 평균, 아래 끝, 위 끝). 후보 − 전수."""
    out = {}
    for metric in ("hit@1", "mrr@10"):
        a, b = metric_values(base, metric), metric_values(run, metric)
        ids = [i for i in b if i in a]
        d = paired_diff_ci([a[i] for i in ids], [b[i] for i in ids])
        mean = float(np.mean([b[i] for i in ids]))
        out[metric] = (mean, d.mean, d.low, d.high)
    return out


def flat768(setup: Setup):
    """인덱스 실험의 기준: 버전 필터 + 전수, 768차원."""
    return flat_run(setup, f"전수 {DIM}차원 + 버전 필터", True, DIM)


def run_of(setup: Setup, index, name: str | None = None):
    return index_run(setup, index, name or index.name, DIM, True)


def exact_top(vectors: np.ndarray, p: Probe):
    flat = FlatIndex()
    flat.add(vectors)
    return search_all(flat, p)


# ---- 늘린 규모(지연·메모리만)

def scaled(vectors: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    """실제 벡터를 차례로 복제해 size개로. 복제본마다 길이 NOISE인
    가우스 잡음을 더하고 길이를 1로(원본 그대로인 첫 바퀴 포함)."""
    rng = np.random.default_rng(seed)
    n, dim = vectors.shape
    out = np.empty((size, dim), dtype=np.float32)
    for start in range(0, size, n):
        part = vectors[:min(n, size - start)]
        if start:
            noise = rng.standard_normal(part.shape, dtype=np.float32)
            part = part + noise * (NOISE / math.sqrt(dim))
        out[start:start + len(part)] = normalize(part)
    return out


def scaled_keeps(setup: Setup, size: int) -> dict[str, Filter]:
    """복제본은 원본의 버전을 물려받는다(필터 마스크도 늘린다)."""
    out = {}
    for name in (LATEST, *VERSIONS):
        base = setup.corpus.keep(None if name == LATEST else name)
        mask = np.resize(base.mask, size)
        out[name] = Filter(mask, base.version, name)
    return out


def scaled_probe(setup: Setup, p: Probe, size: int) -> Probe:
    keeps = scaled_keeps(setup, size)
    return Probe(p.queries, [keeps[k.name] for k in p.keeps], p.full)


def read_scale() -> dict:
    if not SCALE_CACHE.exists():
        return {}
    return json.loads(SCALE_CACHE.read_text("utf-8"))


def save_scale(data: dict) -> None:
    SCALE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    SCALE_CACHE.write_text(json.dumps(data, ensure_ascii=False, indent=1)
                           + "\n", "utf-8")


def mb(nbytes: int) -> str:
    return f"{nbytes / 1e6:,.0f}MB" if nbytes < 1e9 else \
        f"{nbytes / 1e9:,.2f}GB"
