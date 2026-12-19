"""8장 실습이 같이 쓰는 준비: 벡터 검색 위에 키워드 검색과 섞기.

출발점은 7장 ⑤(조항 구조 500 + 최신 버전만, 벡터 검색)다. 같은 청크·같은
평가 세트(fintech-v1 동결본)로 검색기만 바꿔 칸을 만든다.
BM25와 섞기는 API를 부르지 않는다. 질문 벡터는 7장 캐시에서 꺼낸다.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ragkit.eval.bootstrap import Interval, paired_diff_ci
from ragkit.eval.evalset import EvalItem
from ragkit.eval.harness import question_matrix
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import (
    ANSWER_CACHE, JUDGE_CACHE, K_RUN, LATEST, Run, answer_llm, answer_run,
    embed_llm, grade_run, judge, metric_values, open_fintech, search_run,
    tagged,
)
from ragkit.pipeline import Hit
from ragkit.search import top_k
from ragkit.search.bm25 import B, BM25, K1, tokenize
from ragkit.search.hybrid import RRF_K, Ranked, rrf, weighted

USER_DICT = Path("data/fintech-user-dict.txt")
N_FUSE = 50  # 섞기 전에 검색기마다 가져오는 후보 수
ALPHAS = (0.3, 0.5, 0.7)  # 가중합에서 벡터 검색 비중
FUSE_WITH = "pos"  # 섞을 BM25: 사다리의 마지막 칸(결과 전에 정함)
RANK_METRICS = ("hit@1", "mrr@10")  # 8장 주 지표(결정 3)
TAGS = ("조항 번호", "표 근거", "상품명")
HOW_NAMES = {"space": "BM25 공백 분리", "morph": "BM25 형태소",
             "pos": "BM25 품사 고르기"}


# 8장에서 새로 부른 답·채점만 따로 쌓는다(7장 캐시는 읽기만)
ANSWERS_8 = "ch08-answers"
JUDGE_8 = "ch08-judge"


@dataclass
class Setup:
    items: list[EvalItem]
    meta: dict
    dense: Run  # 7장 ⑤ 그대로(벡터 검색)
    queries: np.ndarray  # 질문 벡터(길이 1), items 차례


def prepare(log) -> Setup:
    """7장 ⑤를 다시 만들고 질문 벡터를 준비한다(캐시 재생)."""
    items, meta = open_fintech()
    dense = search_run(LATEST, items, log)
    with friendly_errors():
        queries = question_matrix(embed_llm(log), items)
    dense = replace(dense, recipe=replace(LATEST, name="벡터 검색(7장 ⑤)"))
    return Setup(items, meta, dense, queries)


# ---- 검색기 하나씩

def dense_ranked(setup: Setup, n: int = N_FUSE) -> dict[str, Ranked]:
    """벡터 검색 상위 n개: 청크 벡터와 질문 벡터의 내적."""
    out = {}
    for item, query in zip(setup.items, setup.queries):
        scores = setup.dense.vectors @ query
        out[item.id] = [(int(i), float(scores[i]))
                        for i in top_k(scores, n)]
    return out


def bm25_index(chunks: list, how: str = "pos", user_dict=None,
               k1: float = K1, b: float = B) -> BM25:
    docs = [tokenize(c.text, how, user_dict) for c in chunks]
    return BM25(docs, k1, b)


def bm25_ranked(setup: Setup, how: str = "pos", user_dict=None,
                n: int = N_FUSE, k1: float = K1,
                b: float = B) -> dict[str, Ranked]:
    """BM25 상위 n개(점수가 0인 청크는 빠져 n개보다 적을 수 있다)."""
    index = bm25_index(setup.dense.chunks, how, user_dict, k1, b)
    return {item.id: index.search(tokenize(item.question, how, user_dict),
                                  n)
            for item in setup.items}


def rrf_ranked(dense: dict, keyword: dict,
               k: int = RRF_K) -> dict[str, Ranked]:
    return {i: rrf([dense[i], keyword[i]], k) for i in dense}


def weighted_ranked(dense: dict, keyword: dict,
                    alpha: float) -> dict[str, Ranked]:
    return {i: weighted(dense[i], keyword[i], alpha) for i in dense}


# ---- 칸(Run) 만들기: 7장 점수 함수를 그대로 쓰려고 같은 모양으로

def as_run(setup: Setup, name: str, ranked: dict[str, Ranked]) -> Run:
    """순위만 바꾼 7장 ⑤ 사본(청크·문서·벡터는 같다)."""
    chunks = setup.dense.chunks
    hits = {i: [Hit(chunks[n], s) for n, s in r[:K_RUN]]
            for i, r in ranked.items()}
    recipe = replace(setup.dense.recipe, name=name)
    return replace(setup.dense, recipe=recipe, ranked=hits, rows=[],
                   grades=[])


def ladder(setup: Setup) -> list[Run]:
    """벡터 → BM25 셋 → RRF → 가중합 셋. 한 칸에 하나씩 바꾼다."""
    runs = [setup.dense]
    for how in ("space", "morph", "pos"):
        runs.append(as_run(setup, HOW_NAMES[how],
                           bm25_ranked(setup, how)))
    dense, keyword = dense_ranked(setup), bm25_ranked(setup, FUSE_WITH)
    runs.append(as_run(setup, "하이브리드 RRF",
                       rrf_ranked(dense, keyword)))
    for alpha in ALPHAS:
        runs.append(as_run(setup, f"가중합 α={alpha}",
                           weighted_ranked(dense, keyword, alpha)))
    return runs


def with_user_dict(setup: Setup) -> list[Run]:
    """사용자 사전 한 칸: BM25 품사 고르기와 그것을 섞은 RRF."""
    keyword = bm25_ranked(setup, FUSE_WITH, USER_DICT)
    return [as_run(setup, "BM25 품사 + 사용자 사전", keyword),
            as_run(setup, "RRF + 사용자 사전",
                   rrf_ranked(dense_ranked(setup), keyword))]


# ---- 답과 채점(정답성만)

def answer_and_grade(run: Run, log, only: set[str] | None = None) -> None:
    """1부 최종 답(③)을 내고 정답성만 매긴다(충실도는 재지 않음)."""
    llm = answer_llm(log, ANSWERS_8, (ANSWER_CACHE,))
    answer_run(run, only, llm)
    jg = judge(log, JUDGE_8, (JUDGE_CACHE, "ch06-judge"))
    grade_run(jg, run, faith=False)


# ---- 비교

def paired_ci(base: Run, new: Run, metric: str,
              ids: set[str] | None = None) -> Interval | None:
    a, b = metric_values(base, metric, ids), metric_values(new, metric, ids)
    both = [i for i in b if i in a]
    if not both:
        return None
    return paired_diff_ci([a[i] for i in both], [b[i] for i in both])


def choose_default(dense: Run, hybrid: Run) -> tuple[str, dict]:
    """결정 4(결과 전에 정한 규칙): Hit@1·MRR@10 짝 차이 구간의
    아래 끝이 둘 다 0보다 크면 하이브리드, 아니면 벡터 검색 유지."""
    cis = {m: paired_ci(dense, hybrid, m) for m in RANK_METRICS}
    wins = all(ci.low > 0 for ci in cis.values())
    return ("hybrid" if wins else "dense"), cis


def products() -> list[str]:
    """사용자 사전의 상품 이름(긴 것부터: '정기예금 플러스'가 먼저)."""
    lines = USER_DICT.read_text("utf-8").splitlines()
    names = [ln.split("\t")[0] for ln in lines
             if ln and not ln.startswith("#")]
    return sorted(names, key=len, reverse=True)


def product_in(text: str) -> str | None:
    """글에 나온 상품 이름 하나(가장 긴 것). 띄어쓰기는 무시한다."""
    flat = text.replace(" ", "")
    for name in products():
        if name.replace(" ", "") in flat:
            return name
    return None


def tag_ids(items: list[EvalItem], tag: str) -> set[str]:
    """7장 태그(조항 번호·표 근거) + 상품 이름이 든 질문."""
    if tag == "상품명":
        return {i.id for i in items if i.answerable
                and product_in(i.question)}
    return tagged(items, tag)
