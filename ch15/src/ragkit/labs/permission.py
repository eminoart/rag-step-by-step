"""권한 필터(12장): 권한 밖 근거가 답에 섞이지 않게 검색 안에서 거른다.

uv run python -m ragkit.labs.permission

청크마다 공개 범위(access.py: 문서 경로의 첫 폴더로 정한 가상 값)를
붙이고, 사용자마다 볼 수 있는 범위로 세 방법을 견준다.
  없음  권한을 보지 않는다(버전 필터만)
  사후  버전 필터로 상위 10개를 찾은 뒤 권한 밖을 버린다
  사전  버전 필터 AND 권한으로 검색 안에서 거른다(이 장의 기본)
인덱스는 3부 최종 칸(전수, 3,072차원). 캐시만 써서 API 0회.
표: 상위 5개 가운데 권한 밖 청크 비율(샌 비율), 그런 청크가 하나라도
섞인 문항, 5개를 못 채운 문항, Recall@5(권한 안 근거만 정답),
질문당 검색 시간(평균 ms, CPU마다 다름).
"""

import time
from dataclasses import dataclass, replace

import numpy as np

from ragkit.access import (
    DEV, GROUP_NAMES, OPS, PUBLIC, allowed, group_of,
)
from ragkit.index.base import Filter, narrowed
from ragkit.index.flat import FlatIndex
from ragkit.labs.filter_fail import as_run
from ragkit.labs.fintech import print_cost, search_scores
from ragkit.labs.techdocs import (
    K, K_RUN, evalset_line, keep_for, prepare,
)
from ragkit.pipeline import Hit

USERS = {  # 사용자 → 볼 수 있는 공개 범위
    "신입": frozenset({PUBLIC}),
    "운영팀": frozenset({PUBLIC, OPS}),
    "개발팀": frozenset({PUBLIC, DEV}),
    "외부인": frozenset(),  # 권한 없음: 결과가 0개여야 한다
}
WAYS = ("없음", "사후", "사전")


@dataclass
class User:
    name: str
    groups: frozenset[str]  # 볼 수 있는 공개 범위
    allowed: np.ndarray  # 청크마다 볼 수 있으면 참


def make_users(chunks: list) -> list[User]:
    return [User(name, groups, allowed(chunks, groups))
            for name, groups in USERS.items()]


def keep_of(setup, question: str, user: User, way: str) -> Filter:
    """버전 필터. 사전이면 권한을 AND로 더한다."""
    keep = keep_for(setup, question, True)
    if way == "사전":
        return narrowed(keep, user.allowed, user.groups)
    return keep


def search_one(setup, index, query, question, user, way) -> list:
    """한 질문의 상위 10. 사후면 찾은 뒤 권한 밖을 버린다."""
    keep = keep_of(setup, question, user, way)
    ids, scores = index.search(query, K_RUN, keep)
    pairs = [(i, s) for i, s in zip(ids[0], scores[0]) if i >= 0]
    if way == "사후":
        pairs = [(i, s) for i, s in pairs if user.allowed[i]]
    return pairs


def ranked(setup, index, user, way) -> tuple[dict, float]:
    """문항마다 상위 10과 질문당 평균 시간(ms)."""
    chunks, out, spent = setup.corpus.chunks, {}, 0.0
    for item, query in zip(setup.items, setup.queries):
        start = time.perf_counter()
        pairs = search_one(setup, index, query, item.question, user, way)
        spent += time.perf_counter() - start
        out[item.id] = [Hit(chunks[i], float(s)) for i, s in pairs]
    return out, spent / len(setup.items) * 1000


def leaked(hits: list, groups) -> int:
    """상위 5개 가운데 권한 밖 청크 수."""
    return sum(group_of(h.chunk.doc_id) not in groups for h in hits[:K])


def allowed_items(items, groups) -> list:
    """답 있는 문항에서 권한 안 근거만 남긴다(하나도 없으면 뺌)."""
    out = []
    for item in items:
        if not item.answerable:
            continue
        evidence = [e for e in item.evidence
                    if group_of(e.doc_id) in groups]
        if evidence:
            out.append(replace(item, evidence=evidence))
    return out


def row(setup, found: dict, groups, ms: float) -> str:
    lists = list(found.values())
    shown = sum(min(len(h), K) for h in lists)
    leaks = [leaked(h, groups) for h in lists]
    share = sum(leaks) / shown if shown else 0.0
    mixed = sum(n > 0 for n in leaks)
    short = sum(len(h) < K for h in lists)  # 답에 넣을 5개 못 채움
    items = allowed_items(setup.items, groups)
    return (f"{share:.1%} | {mixed} | {short} | "
            f"{recall(setup, found, items)}({len(items)}) | {ms:.2f} |")


def recall(setup, found: dict, items: list) -> str:
    """권한 안 근거만 정답으로 본 Recall@5(그런 문항이 없으면 -)."""
    if not items:
        return "-"
    run = as_run(setup, "권한", found)
    scores = [r["scores"]["recall@5"] for r in search_scores(run, items)]
    return f"{np.mean(scores):.2f}"


def main() -> None:
    setup = prepare()
    print(evalset_line(setup))
    flat = FlatIndex("전수 3,072")
    flat.add(setup.corpus.vectors)
    rule = ", ".join(f"{GROUP_NAMES[g]} {g}" for g in (PUBLIC, OPS, DEV))
    print(f"[권한] 문서 경로 첫 폴더로 공개 범위: {rule} 등(가상 값)")
    n = len(setup.items)
    print(f"[권한 필터] 전수 3,072차원, 버전 필터 켬, {n}문항, 상위 {K}개")
    print("| 사용자(볼 수 있는 범위) | 권한 필터 | 샌 비율 | 샌 문항 | "
          f"{K}개 미만 문항 | Recall@5(문항) | 질문당 ms |")
    print("|---|---|---|---|---|---|---|")
    for user in make_users(setup.corpus.chunks):
        names = "·".join(GROUP_NAMES[g] for g in GROUP_NAMES
                         if g in user.groups) or "없음"
        for way in WAYS:
            found, ms = ranked(setup, flat, user, way)
            print(f"| {user.name}({names}) | {way} | "
                  + row(setup, found, user.groups, ms))
    print("[읽는 법] 샌 비율은 상위 5개 자리 가운데 권한 밖 청크의 몫. "
          "Recall@5는 권한 안에 근거가 있는 문항만 센다")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
