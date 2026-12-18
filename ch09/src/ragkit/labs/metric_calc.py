"""지표를 2장 q06·q08로 손 계산하고 코드와 맞춰 본다(4장).

uv run python -m ragkit.labs.metric_calc            # q06과 q08
uv run python -m ragkit.labs.metric_calc --id q05   # 다른 문항

q06 "올해 연차 8개 남았는데 내년으로 다 넘어가요?"의 근거는 두 구간이다
(새 공지 ntc-01의 '최대 10일', 옛 규정 reg-01의 '최대 5일'). q08
"맥북 고장났는데 어디다 말해요?"는 정답 청크가 4위에 있다.
v0 상위 10개 청크가 각 구간을 몇 자 덮었는지 보고 Hit@1·Recall@1·
Recall@5·MRR@10·nDCG@10을 식대로 계산한 뒤, score_item과 비교한다.
"""

import argparse
import math

from ragkit.eval.harness import question_matrix, retrieve
from ragkit.eval.retrieval_metrics import (
    MIN_COVER, coverage, covers, overlap, score_item,
)
from ragkit.labs.common import friendly_errors, print_cost
from ragkit.labs.evaluate import evalset_option, open_evalset, v0_llm
from ragkit.labs.rag import POLICY_DIR
from ragkit.pipeline import (
    PipelineConfig, embed_chunks, read_docs, split_chunks,
)

MARKS = "①②③④⑤"


def print_spans(item) -> None:
    print(f"[{item.id}] {item.question}")
    print(f"[근거 구간] {len(item.evidence)}개")
    for mark, e in zip(MARKS, item.evidence):
        quote = " ".join(e.quote.split())
        print(f"  {mark} {e.doc_id} {e.start}–{e.end} "
              f"({e.end - e.start}자) {quote[:34]}…")


def print_ranks(item, ranked) -> list[set[int]]:
    """순위마다 구간별 겹친 글자 수와 정답 여부."""
    covered = coverage(ranked, item.evidence)
    print(f"[상위 10개] 겹친 글자 / 정답 기준(짧은 쪽의 {MIN_COVER:.0%})")
    for rank, (chunk, hit) in enumerate(zip(ranked, covered), 1):
        parts = []
        for mark, e in zip(MARKS, item.evidence):
            got = overlap(chunk, e)
            need = MIN_COVER * min(e.end - e.start, chunk.end - chunk.start)
            parts.append(f"{mark} {got}/{need:g}")
        label = "-"
        if hit:
            label = "정답(" + "".join(MARKS[n] for n in sorted(hit)) + ")"
        print(f"  {rank:>2}. {chunk.doc_id} {chunk.start:>4}–{chunk.end:<4}"
              f" {'  '.join(parts)}  {label}")
    return covered


def top1_by_hand(item, covered) -> dict[str, float]:
    """1위 청크 하나로: Hit@1(하나라도 덮음)과 Recall@1(덮은 비율)."""
    n = len(item.evidence)
    top = sorted(covered[0])
    hit = 1.0 if top else 0.0
    marks = "".join(MARKS[i] for i in top) or "없음"
    print(f"[Hit@1] 1위 청크가 덮은 구간 {marks} → {hit:.0f}"
          f"   (Recall@1은 {len(top)} / {n} = {len(top) / n:.2f})")
    return {"hit@1": hit, "recall@1": len(top) / n}


def by_hand(item, covered, chunks) -> dict[str, float]:
    """식을 그대로 따라 계산하고 과정을 찍는다."""
    scores = top1_by_hand(item, covered)
    n = len(item.evidence)
    found = sorted(set().union(*covered[:5]))
    recall = len(found) / n
    print(f"[Recall@5] 상위 5개가 덮은 구간 "
          f"{''.join(MARKS[i] for i in found) or '없음'} → "
          f"{len(found)} / {n} = {recall:.2f}")

    first = next((r for r, hit in enumerate(covered, 1) if hit), None)
    mrr = 1 / first if first else 0.0
    print(f"[MRR@10] 첫 정답 청크 순위 {first} → 1/{first} = {mrr:.2f}"
          if first else "[MRR@10] 상위 10개에 정답 청크 없음 → 0")

    ranks = [r for r, hit in enumerate(covered, 1) if hit]
    dcg = sum(1 / math.log2(r + 1) for r in ranks)
    relevant = sum(
        any(covers(c, e) for e in item.evidence) for c in chunks
    )
    ideal_ranks = range(1, min(relevant, 10) + 1)
    idcg = sum(1 / math.log2(r + 1) for r in ideal_ranks)
    terms = " + ".join(f"1/log2({r + 1})" for r in ranks) or "0"
    ideal = " + ".join(f"1/log2({r + 1})" for r in ideal_ranks)
    print(f"[nDCG@10] DCG = {terms} = {dcg:.3f}")
    print(f"          정답 청크는 전체 {relevant}개 → 이상적인 순서의 "
          f"DCG = {ideal} = {idcg:.3f}")
    print(f"          nDCG = {dcg:.3f} / {idcg:.3f} = {dcg / idcg:.2f}")
    return scores | {"recall@5": recall, "mrr@10": mrr,
                     "ndcg@10": dcg / idcg}


def main() -> None:
    parser = argparse.ArgumentParser(description="지표 손 계산")
    parser.add_argument("--id", nargs="+", default=["q06", "q08"])
    evalset_option(parser)
    args = parser.parse_args()

    items, _ = open_evalset(args.evalset)
    by_id = {i.id: i for i in items}
    llm = v0_llm()
    chunks = split_chunks(read_docs(POLICY_DIR), PipelineConfig())
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        for item_id in args.id:
            show(llm, by_id[item_id], vectors, chunks)
    print_cost(llm)


def show(llm, item, vectors, chunks) -> None:
    """한 문항: 근거 구간 → 상위 10개 → 손 계산 → 코드와 비교."""
    query = question_matrix(llm, [item])
    ranked = [hit.chunk for hit in retrieve(query, vectors, chunks)[0]]
    print_spans(item)
    covered = print_ranks(item, ranked)
    hand = by_hand(item, covered, chunks)
    code = score_item(ranked, item.evidence, chunks)
    same = all(math.isclose(hand[k], code[k]) for k in hand)
    print("[코드] score_item: " + ", ".join(
        f"{k} {code[k]:.2f}" for k in hand)
        + ("  (손 계산과 같음)" if same else "  (손 계산과 다름!)"))


if __name__ == "__main__":
    main()
