"""실패 사례: 근거를 청크 id로 적으면 청크 크기를 바꾸는 순간 무너진다.

uv run python -m ragkit.labs.chunk_ids

같은 평가 세트를 세 가지로 적는다.
  구간판: 근거 = 문서 안 글자 위치(이 책의 방식)
  번호 id판: 근거 = 그 구간을 덮은 청크의 문서 안 번호(ntc-01#0)
  해시 id판: 근거 = 그 청크 글의 해시(ntc-01-3f2a9c1e). 도구들이
             청크 id를 만드는 흔한 방식
id는 청크 500자 기준으로 적고, 청크를 300자로 바꿔 Recall@5를 잰다.
300자 청크 벡터는 cache/ch04-chunk300.jsonl에서 재생된다.
"""

import argparse
import hashlib

from ragkit.eval.bootstrap import bootstrap_ci
from ragkit.eval.harness import answerable, question_matrix, retrieve
from ragkit.eval.retrieval_metrics import covers, score_item
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.evaluate import EVAL_CACHE, evalset_option, open_evalset
from ragkit.labs.rag import CACHE_NAME, POLICY_DIR
from ragkit.pipeline import (
    Chunk, PipelineConfig, embed_chunks, read_docs, split_chunks,
)

BIG = PipelineConfig()  # 500자, 겹침 100(평가 세트를 만들 때)
SMALL = PipelineConfig(chunk_size=300)  # 겹침은 그대로 100
K = 5


def number_ids(chunks: list[Chunk]) -> list[str]:
    """문서마다 0부터 센 청크 번호: reg-01#0, reg-01#1, …"""
    ids, seen = [], {}
    for c in chunks:
        n = seen.get(c.doc_id, 0)
        ids.append(f"{c.doc_id}#{n}")
        seen[c.doc_id] = n + 1
    return ids


def hash_ids(chunks: list[Chunk]) -> list[str]:
    """청크 글의 해시 앞 8자: 글이 한 자라도 바뀌면 다른 id."""
    return [f"{c.doc_id}-{hashlib.sha1(c.text.encode()).hexdigest()[:8]}"
            for c in chunks]


SCHEMES = {"번호 id판": number_ids, "해시 id판": hash_ids}


def gold_ids(item, chunks: list[Chunk], ids: list[str]) -> list[set[str]]:
    """근거 구간마다 그것을 덮은 청크의 id들(500자 청크 기준)."""
    return [{i for c, i in zip(chunks, ids) if covers(c, span)}
            for span in item.evidence]


def id_recall(top_ids: list[str], gold: list[set[str]]) -> float:
    """상위 K개 id 중 정답 id가 있는 근거 구간의 비율."""
    return sum(bool(g & set(top_ids[:K])) for g in gold) / len(gold)


def measure(llm, items, config: PipelineConfig) -> dict:
    """한 청크 설정에서 판마다 문항별 Recall@5."""
    big = split_chunks(read_docs(POLICY_DIR), BIG)
    chunks = split_chunks(read_docs(POLICY_DIR), config)
    rankings = retrieve(question_matrix(llm, items),
                        embed_chunks(llm, chunks), chunks)
    tops = [[chunks.index(h.chunk) for h in hits] for hits in rankings]
    scores = {"구간판": [
        score_item([h.chunk for h in hits], item.evidence,
                   chunks)[f"recall@{K}"]
        for item, hits in zip(items, rankings)
    ]}
    for name, make_ids in SCHEMES.items():
        old, new = make_ids(big), make_ids(chunks)
        scores[name] = [
            id_recall([new[r] for r in top], gold_ids(item, big, old))
            for item, top in zip(items, tops)
        ]
    return {"chunks": chunks, "scores": scores}


def fmt(scores) -> str:
    ci = bootstrap_ci(scores)
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def print_row(label: str, result: dict) -> None:
    s = result["scores"]
    wrong = sum(a != b for a, b in zip(s["구간판"], s["번호 id판"]))
    print(f"| {label} | {len(result['chunks'])} | {fmt(s['구간판'])} | "
          f"{fmt(s['번호 id판'])} | {fmt(s['해시 id판'])} | {wrong} |")


def show_example(items, small: list[Chunk]) -> None:
    """같은 번호가 300자에서는 다른 글을 가리키는 문항 하나."""
    big = split_chunks(read_docs(POLICY_DIR), BIG)
    old, new = number_ids(big), number_ids(small)
    for item in items:
        for span in item.evidence:
            gid = sorted(gold_ids(item, big, old)[0])[0]
            same = small[new.index(gid)] if gid in new else None
            if same is None or covers(same, span):
                continue
            print(f"[예] {item.id} 근거 {span.doc_id} {span.start}–"
                  f"{span.end}: 500자에서 {gid}는 "
                  f"{big[old.index(gid)].start}–{big[old.index(gid)].end}, "
                  f"300자에서 {gid}는 {same.start}–{same.end}(근거 밖)")
            return


def main() -> None:
    parser = argparse.ArgumentParser(description="청크 id판 평가 세트")
    evalset_option(parser)
    args = parser.parse_args()
    items, meta = open_evalset(args.evalset)
    items = answerable(items)
    llm = cached_gemini("ch04-chunk300", reuse=(CACHE_NAME, EVAL_CACHE))
    print(f"[평가 세트] {meta['name']} 답 있음 {len(items)}문항. "
          "id판은 500자 청크로 근거를 적음")
    print(f"| 청크 설정 | 청크 수 | 구간판 Recall@{K} | 번호 id판 | "
          "해시 id판 | 번호 id판이 구간판과 다른 문항 |")
    print("|---|---|---|---|---|---|")
    with friendly_errors():
        print_row("500자(만들 때와 같음)", measure(llm, items, BIG))
        small = measure(llm, items, SMALL)
    print_row("300자", small)
    show_example(items, small["chunks"])
    print_cost(llm)


if __name__ == "__main__":
    main()
