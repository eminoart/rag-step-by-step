"""실패 사례(12장): nprobe를 낮추고 버전 필터를 검색 '뒤에' 걸면.

uv run python -m ragkit.labs.filter_fail

FAISS IVF(nlist √N)에서 두 방법을 견준다.
  사전 필터  검색 안에서 그 버전 청크만 본다(sel, 이 장의 기본)
  사후 필터  버전을 가리지 않고 상위 10개를 찾은 뒤 다른 버전을 버린다
묶음마다 남은 결과 수(평균·최소), 답에 넣을 5개를 못 채운 문항,
결과가 하나도 없는 문항, Hit@1·MRR@10·Recall@5.
"""

import numpy as np

from ragkit.index.base import retuned
from ragkit.index.faiss_store import FaissIVF
from ragkit.labs.fintech import Recipe, Run, metric_values, print_cost
from ragkit.labs.index_rules import DIM
from ragkit.labs.index_runs import nlist_for
from ragkit.labs.techdocs import (
    K, K_RUN, VERSIONS, evalset_line, keep_for, prepare, tagged_ids,
)
from ragkit.pipeline import Hit
from ragkit.search import normalize

NPROBES = (1, 4, 16)


def ranked(setup, index, after: bool) -> dict:
    """문항마다 상위 10(after면 사후 필터: 거른 뒤 남은 것만)."""
    chunks = setup.corpus.chunks
    queries = normalize(setup.queries[:, :DIM])
    out = {}
    for item, query in zip(setup.items, queries):
        keep = keep_for(setup, item.question, True)
        if after:
            ids, scores = index.search(query, K_RUN)
            pairs = [(i, s) for i, s in zip(ids[0], scores[0])
                     if i >= 0 and keep.mask[i]]
        else:
            ids, scores = index.search(query, K_RUN, keep)
            pairs = [(i, s) for i, s in zip(ids[0], scores[0]) if i >= 0]
        out[item.id] = [Hit(chunks[i], float(s)) for i, s in pairs]
    return out


def as_run(setup, name: str, found: dict) -> Run:
    docs = {d.id: d for d in setup.corpus.docs}
    return Run(Recipe(name, None), setup.items, docs, setup.corpus.chunks,
               setup.corpus.cut(DIM), found, setup.log)


def line(run: Run, ids: set[str]) -> str:
    counts = [len(run.ranked[i]) for i in ids]
    short = sum(n < K for n in counts)  # 답에 넣을 5개를 못 채움
    empty = sum(n == 0 for n in counts)
    scores = [np.mean(list(metric_values(run, m, ids).values()))
              for m in ("hit@1", "mrr@10", "recall@5")]
    return (f"{np.mean(counts):.1f} | {min(counts)} | {short} | {empty} | "
            + " | ".join(f"{x:.2f}" for x in scores) + " |")


def twin_share(chunks) -> float:
    """다른 버전에 글이 똑같은 청크가 있는 비율."""
    seen: dict[str, set] = {}
    for c in chunks:
        seen.setdefault(c.text, set()).add(c.meta["version"])
    return float(np.mean([len(seen[c.text]) > 1 for c in chunks]))


def main() -> None:
    setup = prepare()
    print(evalset_line(setup))
    vectors = setup.corpus.cut(DIM)
    ivf = FaissIVF(nlist_for(len(vectors)))
    ivf.add(vectors)
    answerable = {i.id for i in setup.items if i.answerable}
    groups = {f"버전 {v}": tagged_ids(setup.items, v) & answerable
              for v in VERSIONS}
    groups["버전 없음(최신 버전만)"] = tagged_ids(setup.items, "-") & answerable
    print(f"[실패 사례] FAISS IVF nlist {ivf.nlist}, 상위 {K_RUN}개, "
          "답 있는 문항만")
    print(f"| nprobe | 필터 | 묶음 | 남은 결과 평균 | 최소 | {K}개 미만 "
          "문항 | 0개 문항 | Hit@1 | MRR@10 | Recall@5 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for n in NPROBES:
        index = retuned(ivf, nprobe=n)
        for after in (True, False):
            how = "사후" if after else "사전"
            run = as_run(setup, how, ranked(setup, index, after))
            for name, ids in groups.items():
                print(f"| {n} | {how} | {name}({len(ids)}) | "
                      + line(run, ids))
    print(f"[까닭] 청크 {twin_share(setup.corpus.chunks):.0%}는 다른 버전에 "
          "글이 똑같은 짝이 있다(벡터도 같아 같은 군집에 든다). 사후 "
          "필터는 그 짝을 버려 결과가 반쯤 줄지만 한 버전이 통째로 "
          "빠지지는 않았다")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
