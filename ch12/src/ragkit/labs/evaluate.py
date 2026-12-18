"""v0 검색을 평가 세트로 잰다: 점수표·k별 Recall·유형별·말투별(4장).

uv run python -m ragkit.labs.evaluate                  # v0 기준선
uv run python -m ragkit.labs.evaluate --min-cover 0    # 1자만 겹쳐도 정답
uv run python -m ragkit.labs.evaluate --show c059 --vs policy-v1-draft
                                       # 한 문항, 초안·동결본 나란히

평가 세트는 policy-v1(동결본)이 있으면 그것을, 없으면 검토 전 초안
policy-v1-draft를 쓴다(--evalset으로 고를 수 있음). 실행 기록은
runs/<평가 세트>/<실행일>-<이름>.json에 남는다. 2장 색인·질문 벡터는
cache/ch02-rag.jsonl에서, 새 질문 벡터는 cache/ch04-eval.jsonl에서.
"""

import argparse
import sys
from pathlib import Path

from ragkit.eval.evalset import (
    EVALSET_DIR, DocsChangedError, FrozenChangedError, check_docs,
    load_evalset,
)
from ragkit.eval.harness import (
    KS, answerable, question_matrix, retrieve, run_config, score_rows,
)
from ragkit.eval.own_docs import read_folder
from ragkit.eval.report import (
    NAMES, group_table, header, k_curve, make_run, save_run, score_table,
)
from ragkit.eval.retrieval_metrics import MIN_COVER, coverage, score_item
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME, POLICY_DIR
from ragkit.pipeline import (
    Doc, PipelineConfig, embed_chunks, read_docs, split_chunks,
)

EVAL_CACHE = "ch04-eval"


def default_evalset() -> str:
    """동결본이 있으면 동결본, 없으면 검토 전 초안."""
    if (EVALSET_DIR / "policy-v1.jsonl").exists():
        return "policy-v1"
    return "policy-v1-draft"


def evalset_option(parser: argparse.ArgumentParser) -> None:
    """4장 실습 명령이 함께 쓰는 --evalset(기본: 동결본, 없으면 초안)."""
    parser.add_argument("--evalset", default=default_evalset(),
                        help="평가 세트 이름(evalsets/<이름>.jsonl)")


def open_evalset(name: str):
    """평가 세트를 읽는다. 없거나, 동결 뒤 파일이나 문서가 바뀌었으면
    안내하고 멈춘다."""
    try:
        items, meta = load_evalset(name)
    except FileNotFoundError:
        sys.exit(f"평가 세트를 찾지 못했습니다: {EVALSET_DIR}/{name}.jsonl\n"
                 "  프로젝트 폴더에서 실행하세요. 초안은 "
                 "labs.make_evalset으로 만듭니다.")
    except FrozenChangedError as e:
        sys.exit(str(e))
    try:
        check_docs(items, meta, evalset_docs(meta))
    except DocsChangedError as e:
        sys.exit(str(e))
    return items, meta


def evalset_docs(meta: dict) -> list[Doc]:
    """평가 세트를 만든 문서(머리 정보 docs, 없으면 책의 data/policy)."""
    if meta.get("docs"):
        return read_folder(Path(meta["docs"]))
    return read_docs(POLICY_DIR)


def v0_llm(costs=None):
    """v0와 같은 Gemini. 앞 장 캐시(2장 색인·질문)를 먼저 찾아 쓴다."""
    return cached_gemini(EVAL_CACHE, costs=costs, reuse=(CACHE_NAME,))


def run_v0(llm, evalset: str, name: str = "v0",
           min_cover: float = MIN_COVER) -> dict:
    """v0 검색으로 답 있는 문항을 모두 재고 실행 기록을 만든다."""
    items, meta = open_evalset(evalset)
    items = answerable(items)
    config = PipelineConfig()
    chunks = split_chunks(read_docs(POLICY_DIR), config)
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        queries = question_matrix(llm, items)
    rankings = retrieve(queries, vectors, chunks)
    rows = score_rows(items, rankings, chunks, min_cover)
    return make_run(name, rows, meta, run_config(llm, config, min_cover))


# ---- 한 문항 보기: 같은 검색 결과를 정답지마다 나란히(--show)

SHOW_K = 5
SHOW_METRICS = ("mrr@10", "hit@1", "recall@1", "recall@3", "recall@5",
                "ndcg@10")
MARKS = "①②③④⑤⑥⑦⑧⑨"


def find_item(evalset: str, item_id: str):
    items, _ = open_evalset(evalset)
    for item in items:
        if item.id == item_id:
            return item
    sys.exit(f"{evalset}에 {item_id} 문항이 없습니다.")


def span_text(span) -> str:
    return f"{span.doc_id} {span.start}–{span.end}"


def short(text: str, width: int = 32) -> str:
    return text if len(text) <= width else text[:width] + "…"


def show_item(llm, item_id: str, evalsets: list[str],
              min_cover: float = MIN_COVER) -> None:
    """한 문항을 한 번 검색하고, 정답지마다 맞은 청크·지표를 나란히."""
    items = [find_item(name, item_id) for name in evalsets]
    if not items[0].answerable:
        sys.exit(f"{item_id}는 답 없음 문항이라 검색 지표가 없습니다.")
    if len({item.question for item in items}) > 1:
        sys.exit(f"{item_id}의 질문이 정답지마다 달라 나란히 볼 수 없습니다.")
    chunks = split_chunks(read_docs(POLICY_DIR), PipelineConfig())
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        query = question_matrix(llm, items[:1])
    hits = retrieve(query, vectors, chunks)[0]
    print(f"[문항] {item_id}({items[0].tags['type']}): {items[0].question}")
    for name, item in zip(evalsets, items):
        print(f"[정답지] {name}")
        for n, e in enumerate(item.evidence):
            print(f"  {MARKS[n]} {span_text(e)} {short(e.quote)}")
    print_hits(hits, items, evalsets, min_cover)
    print_scores(hits, items, evalsets, chunks, min_cover)


def table_head(first: list[str], evalsets: list[str]) -> None:
    cols = first + evalsets
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))


def print_hits(hits, items, evalsets, min_cover: float) -> None:
    """상위 5개. 칸마다 그 정답지에서 이 청크가 덮은 근거 번호."""
    ranked = [hit.chunk for hit in hits]
    marks = [coverage(ranked, item.evidence, min_cover) for item in items]
    table_head(["순위", "청크", "유사도"], evalsets)
    for rank, hit in enumerate(hits[:SHOW_K], 1):
        cells = ["".join(MARKS[n] for n in sorted(m[rank - 1])) or "-"
                 for m in marks]
        print(f"| {rank} | {span_text(hit.chunk)} | {hit.score:.3f} | "
              + " | ".join(cells) + " |")


def print_scores(hits, items, evalsets, chunks, min_cover: float) -> None:
    ranked = [hit.chunk for hit in hits]
    scores = [score_item(ranked, item.evidence, chunks, KS, min_cover)
              for item in items]
    table_head(["지표"], evalsets)
    for metric in SHOW_METRICS:
        values = " | ".join(f"{s[metric]:.2f}" for s in scores)
        print(f"| {NAMES[metric]} | {values} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="v0 검색 점수표")
    evalset_option(parser)
    parser.add_argument("--name", default="v0")
    parser.add_argument("--min-cover", type=float, default=MIN_COVER,
                        help="정답 청크 기준(근거 구간을 덮은 비율)")
    parser.add_argument("--show", metavar="ID",
                        help="한 문항의 상위 5개와 지표만 본다(기록 안 남김)")
    parser.add_argument("--vs", metavar="평가세트",
                        help="--show와 함께: 이 정답지로도 나란히 잰다")
    args = parser.parse_args()
    if args.vs and not args.show:
        parser.error("--vs는 --show와 함께 씁니다")
    if args.show:
        llm = v0_llm()
        names = [args.vs, args.evalset] if args.vs else [args.evalset]
        show_item(llm, args.show, names, args.min_cover)
        print_cost(llm)
        return

    name = args.name
    if args.min_cover != MIN_COVER:
        name += f"-cover{args.min_cover:g}"
    llm = v0_llm()
    run = run_v0(llm, args.evalset, name, args.min_cover)

    print("\n".join(header(run)))
    print(score_table(run))
    print(f"[k별 Recall] {k_curve(run)}")
    print("[유형별]")
    print(group_table(run, "type"))
    print("[말투별]")
    print(group_table(run, "style"))
    print(f"[저장] {save_run(run)}")
    print_cost(llm)


if __name__ == "__main__":
    main()
