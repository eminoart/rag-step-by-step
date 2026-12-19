"""11장·부록 ① 실습이 같이 쓰는 준비: 모델 칸, 학습 쌍, 판정.

출발점은 2부 기본(벡터 검색 gemini-embedding-2, structure-500, 최신 버전만,
③ 읽기, 리랭커 없음)이다. 10장에서 통과한 칸이 없어 9장과 같다.
같은 평가 세트(fintech-v1 76문항)·같은 짝지은 부트스트랩으로 잰다.

판정(8일차 결정 6, 결과를 보기 전에 정한 규칙)
  효과  원 모델 대비 짝 차이. 보고만 한다
  채택  2부 기본 대비 Hit@1·MRR@10 짝 차이 구간 아래 끝 > 0,
        리랭커는 추가 지연 p95 ≤ 1초도. 넘으면 2부 최종에 넣는다
"""

import json
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import numpy as np

from ragkit.chunk import embed_chunks
from ragkit.cost import CostLog
from ragkit.embed import (
    E5_SMALL, OpenModel, OpenVectors, encode, load_model, open_vectors,
    tuned,
)
from ragkit.finetune.leak import Leak, drop_leaks, find_leaks
from ragkit.finetune.negatives import clean_negative, hard_negative
from ragkit.finetune.pairs import Pair, make_pairs, pair_llm
from ragkit.finetune.train import MODELS_DIR, Example
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.fintech import Run, embed_llm
from ragkit.labs.keyword import Setup, as_run
from ragkit.labs.rerank_runs import Cell, rerank_cell
from ragkit.labs.transform_runs import rank_ok, ranked_by, tally
from ragkit.pipeline import embed_texts
from ragkit.rerank import SMALL, Model, Reranker
from ragkit.search import normalize

EMBED_CACHE = "ch11-embed"  # 학습 질문의 Gemini 벡터(누수 검사·네거티브)
RERANK_CACHE = Path("cache/ch11-rerank.jsonl")  # 미세조정 A 점수
TRAIN_LOG = Path("cache/ch11-train.json")  # 학습 시간·장비·줄 수
POOL = 10  # 리랭커 후보 수(9장 A 후보 10, 지연이 가장 작은 칸)
BUDGET = 1.0  # 리랭커 추가 지연 p95 예산, 초(결정 6)

E5_TUNED = tuned(E5_SMALL, "e5-small-ft", MODELS_DIR / "e5-small-ft")
E5_LEAKED = tuned(E5_SMALL, "e5-small-leak", MODELS_DIR / "e5-small-leak")
A_TUNED = Model(str(MODELS_DIR / "reranker-a-ft"), "", "리랭커 A 미세조정")


# ---- 모델 칸: 같은 청크·같은 문항, 벡터만 바꾼다

def vector_run(setup: Setup, name: str, chunks: np.ndarray,
               queries: np.ndarray) -> Run:
    ranked = {item.id: ranked_by(chunks, query[None, :])
              for item, query in zip(setup.items, queries)}
    return as_run(setup, name, ranked)


def cut_run(setup: Setup, dim: int, name: str) -> Run:
    """3,072차원 벡터의 앞 dim개만 쓰고 길이를 다시 1로(3장 MRL)."""
    return vector_run(setup, name,
                      normalize(setup.dense.vectors[:, :dim]),
                      normalize(setup.queries[:, :dim]))


def open_run(setup: Setup, model: OpenModel, name: str,
             fresh: bool = False) -> tuple[Run, OpenVectors]:
    texts = [c.text for c in setup.dense.chunks]
    questions = [i.question for i in setup.items]
    with friendly_errors():
        found = open_vectors(model, texts, questions, fresh)
    return vector_run(setup, name, found.chunks, found.queries), found


def gemini_index(setup: Setup) -> dict:
    """청크 124개를 Gemini로 임베딩할 때의 호출·토큰·비용(캐시 재생)."""
    log = CostLog()
    with friendly_errors():
        embed_chunks(embed_llm(log), setup.dense.chunks)
    return tally(log)


# ---- 학습 쌍: 만들기 → 누수 검사 → 하드 네거티브

@dataclass
class PairSet:
    pairs: list[Pair]  # 만든 쌍 전부
    vectors: np.ndarray  # 학습 질문의 Gemini 벡터(pairs 차례)
    leaks: list[Leak]  # 누수 검사에 걸린 쌍
    kept: list[Pair]  # 학습에 쓰는 쌍
    gen: CostLog  # 합성 호출(캐시 재생이어도 토큰은 남음)
    embed: CostLog  # 학습 질문 임베딩


def pair_set(setup: Setup, log: CostLog) -> PairSet:
    run = setup.dense
    gen_log, embed_log = CostLog(log.path), CostLog(log.path)
    with friendly_errors():
        pairs = make_pairs(pair_llm(gen_log), run.chunks, run.titles())
        vectors = question_vectors(pairs, embed_log)
    log.entries += gen_log.entries + embed_log.entries  # [비용] 줄에도
    leaks = find_leaks(pairs, vectors, setup.items, setup.queries)
    return PairSet(pairs, vectors, leaks, drop_leaks(pairs, leaks),
                   gen_log, embed_log)


def question_vectors(pairs: list[Pair], log: CostLog) -> np.ndarray:
    """청크마다 질문 3개를 한 번에 임베딩한다(질문 쪽 접두어)."""
    llm = cached_gemini(EMBED_CACHE, costs=log, compact=True, gz=True)
    rows = []
    for _, group in groupby(pairs, key=lambda p: p.chunk):
        texts = [p.question for p in group]
        rows.append(embed_texts(llm, texts, "query"))
    return normalize(np.concatenate(rows))


@dataclass(frozen=True)
class Negative:
    query: str
    positive: int  # 청크 번호
    negative: int
    why: str  # 형제 상품·다른 문서·같은 상품 다른 문서


def negatives(setup: Setup, questions: list[str], positives: list[int],
              vectors: np.ndarray) -> list[Negative]:
    """질문마다 2부 기본 검색 상위 10에서 하드 네거티브 하나."""
    run, out = setup.dense, []
    titles = run.titles()
    for q, pos, vector in zip(questions, positives, vectors):
        ranked = [n for n, _ in ranked_by(run.vectors, vector[None, :])]
        found = hard_negative(run.chunks[pos].doc_id, ranked, run.chunks,
                              titles)
        if found is not None:
            out.append(Negative(q, pos, found[0], found[1]))
    return out


def pair_negatives(setup: Setup, ps: PairSet) -> list[Negative]:
    keep = {p.id for p in ps.kept}
    rows = [(p, v) for p, v in zip(ps.pairs, ps.vectors) if p.id in keep]
    return negatives(setup, [p.question for p, _ in rows],
                     [p.chunk for p, _ in rows],
                     np.array([v for _, v in rows]))


def examples(setup: Setup, found: list[Negative]) -> list[Example]:
    chunks = setup.dense.chunks
    return [Example(n.query, chunks[n.positive].text,
                    chunks[n.negative].text) for n in found]


# ---- 일부러 섞는 칸: 평가 질문 + 그 정답 청크

def gold_chunk(item, chunks: list) -> int:
    """평가 문항의 첫 근거와 가장 많이 겹치는 청크 번호."""
    ev = item.evidence[0]

    def overlap(n: int) -> int:
        c = chunks[n]
        if c.doc_id != ev.doc_id:
            return -1
        return min(c.end, ev.end) - max(c.start, ev.start)

    return max(range(len(chunks)), key=overlap)


def leaked_negatives(setup: Setup) -> list[Negative]:
    """답 있는 평가 문항을 학습 쌍 꼴로(부록 ① 실패 장면 전용)."""
    rows = [(i, q) for i, q in zip(setup.items, setup.queries)
            if i.answerable]
    chunks = setup.dense.chunks
    return negatives(setup, [i.question for i, _ in rows],
                     [gold_chunk(i, chunks) for i, _ in rows],
                     np.array([q for _, q in rows]))


@dataclass(frozen=True)
class EvalPair:
    """누수 검사에 넣을 수 있게 Pair와 같은 이름의 칸만."""

    id: str
    question: str


# ---- 학습 기록(시간·장비·줄 수)

def train_hit(model: OpenModel, setup: Setup, pairs: list[Pair]) -> float:
    """학습 질문으로 찾았을 때 그 질문을 만든 청크가 1위인 비율.
    학습에 쓴 질문이라 실력 점수가 아니다(판정에 쓰지 않음)."""
    with friendly_errors():
        encoder = load_model(model)
    texts = [model.doc_prefix + c.text for c in setup.dense.chunks]
    asked = [model.query_prefix + p.question for p in pairs]
    best = (encode(encoder, asked) @ encode(encoder, texts).T).argmax(1)
    return float(np.mean([b == p.chunk for b, p in zip(best, pairs)]))


def save_trained(key: str, trained, pairs: int, **extra) -> None:
    log = read_trained()
    log[key] = {"seconds": trained.seconds, "device": trained.device,
                "examples": trained.examples, "pairs": pairs} | extra
    TRAIN_LOG.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1)
                         + "\n", "utf-8")


def read_trained() -> dict:
    if not TRAIN_LOG.exists():
        return {}
    return json.loads(TRAIN_LOG.read_text("utf-8"))


# ---- 리랭커 칸: 9장 하이브리드 RRF 후보 10을 다시 고른다

def reranker_cell(setup: Setup, pool: dict, model: Model, name: str,
                  path: Path, device: str = "cpu") -> Cell:
    ranker = Reranker(model, path, device=device)
    with friendly_errors():
        return rerank_cell(setup, pool, ranker, POOL, name)


def original_a(setup: Setup, pool: dict) -> Cell:
    """원 리랭커 A: 9장 캐시(cache/ch09-rerank.jsonl)에서 재생."""
    return reranker_cell(setup, pool, SMALL, "원 리랭커 A",
                         Path("cache/ch09-rerank.jsonl"))


def tuned_a(setup: Setup, pool: dict, device: str) -> Cell:
    return reranker_cell(setup, pool, A_TUNED, "미세조정 리랭커 A",
                         RERANK_CACHE, device)


# ---- 판정(결정 6, 결과를 보기 전에 정한 규칙)

def adopt(base: Run, run: Run, p95: float | None = None) -> bool:
    """2부 기본 대비 순위 조건. 리랭커(p95를 줌)는 지연 예산도."""
    ok, _ = rank_ok(base, run)
    return ok and (p95 is None or p95 <= BUDGET)


# ---- 결과를 본 뒤 고친 칸(작가 결정 11, 판정 밖 참고)
# 정답과 줄을 공유하는 네거티브를 거르고 같은 설정으로 다시 학습한다.
# adopt·2부 최종에는 넣지 않는다. 모델·기록·캐시는 새 이름으로 둔다.

CLEAN_LOG = Path("cache/ch11-train-clean.json")
CLEAN_RERANK_CACHE = Path("cache/ch11-rerank-clean.jsonl")
E5_CLEAN = tuned(E5_SMALL, "e5-small-clean", MODELS_DIR / "e5-small-clean")
A_CLEAN = Model(str(MODELS_DIR / "reranker-a-clean"), "",
                "리랭커 A 미세조정(거른 네거티브)")


def clean_negatives(setup: Setup, ps: PairSet) -> list[Negative]:
    """pair_negatives와 같되 정답과 줄을 공유하는 후보는 건너뛴다."""
    run, out = setup.dense, []
    titles, keep = run.titles(), {p.id for p in ps.kept}
    for p, vector in zip(ps.pairs, ps.vectors):
        if p.id not in keep:
            continue
        ranked = [n for n, _ in ranked_by(run.vectors, vector[None, :])]
        pos = run.chunks[p.chunk]
        found = clean_negative(pos.doc_id, ranked, run.chunks, titles,
                               pos.text)
        if found is not None:
            out.append(Negative(p.question, p.chunk, found[0], found[1]))
    return out


def save_clean(key: str, trained, pairs: int, **extra) -> None:
    """고친 칸의 학습 기록(책의 ch11-train.json은 건드리지 않음)."""
    log = read_clean()
    log[key] = {"seconds": trained.seconds, "device": trained.device,
                "examples": trained.examples, "pairs": pairs} | extra
    CLEAN_LOG.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_LOG.write_text(json.dumps(log, ensure_ascii=False, indent=1)
                         + "\n", "utf-8")


def read_clean() -> dict:
    if not CLEAN_LOG.exists():
        return {}
    return json.loads(CLEAN_LOG.read_text("utf-8"))


def clean_a(setup: Setup, pool: dict, device: str) -> Cell:
    name = "미세조정 리랭커 A(거른 네거티브)"
    return reranker_cell(setup, pool, A_CLEAN, name, CLEAN_RERANK_CACHE,
                         device)
