"""3장 실험(접두어 3변형·768차원)을 평가 세트로 다시 잰다(4장).

uv run python -m ragkit.labs.variants

3장은 2장 질문 9문항(답 있는 것)으로 재서 "정답 문서 9/9, 차이 없음"
이었다. 같은 설정을 평가 세트 전체로 재고, 기준(v0)과의 차이를 같은
문항끼리 짝지은 부트스트랩 구간으로 본다. 벡터는 앞 장 캐시
(ch02-rag·ch03-prefix·ch03-dim768)와 cache/ch04-variants.jsonl에서.
"""

import argparse

from ragkit.config import LOG_DIR
from ragkit.cost import CostLog
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.eval.harness import (
    answerable, question_matrix, retrieve, run_config, score_rows,
)
from ragkit.eval.report import NAMES, header, make_run, save_run
from ragkit.labs.baseline import pad
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.dims import SMALL_DIM
from ragkit.labs.evaluate import evalset_option, open_evalset
from ragkit.labs.prefix import PlainGemini
from ragkit.labs.rag import POLICY_DIR
from ragkit.llm import GeminiLLM
from ragkit.pipeline import (
    PipelineConfig, embed_chunks, read_docs, split_chunks,
)
from ragkit.search import normalize

CACHE = "ch04-variants"
REUSE = ("ch02-rag", "ch03-prefix", "ch03-dim768")


def gemini(costs: CostLog, llm: GeminiLLM | None = None):
    return cached_gemini(CACHE, llm, costs, REUSE)


def build_variants(items, chunks, costs):
    """(이름, 실행 이름, 질문 벡터, 청크 벡터, 설정을 알려 줄 llm)."""
    base = gemini(costs)
    plain = gemini(costs, PlainGemini())
    small = gemini(costs, GeminiLLM(embed_dim=SMALL_DIM))
    docs = embed_chunks(base, chunks)
    queries = question_matrix(base, items)
    return [
        ("기준(v0)", "v0", queries, docs, base),
        ("질의에 문서 접두어", "q-doc-prefix",
         question_matrix(base, items, task="document"), docs, base),
        ("질의 접두어 없음", "q-no-prefix",
         question_matrix(plain, items), docs, base),
        ("양쪽 다 접두어 없음", "no-prefix",
         question_matrix(plain, items), embed_chunks(plain, chunks), plain),
        ("768차원, API", "dim768-api",
         question_matrix(small, items), embed_chunks(small, chunks), small),
        ("768차원, 잘라 쓰기", "dim768-cut",
         normalize(queries[:, :SMALL_DIM]),
         normalize(docs[:, :SMALL_DIM]), small),
    ]


def seed_mean(run: dict) -> str:
    """2장 질문(seed)만의 Recall@5 평균: 3장이 본 문항."""
    scores = [r["scores"]["recall@5"] for r in run["rows"]
              if r["source"] == "seed"]
    return f"{sum(scores) / len(scores):.2f}({len(scores)}문항)"


def cell(base: dict, run: dict, metric: str) -> str:
    """점수 [구간] / 기준과의 짝지은 차이 [구간]과 판단."""
    new = [r["scores"][metric] for r in run["rows"]]
    ci = bootstrap_ci(new)
    text = f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"
    if run is base:
        return text + " | -"
    old = [r["scores"][metric] for r in base["rows"]]
    d = paired_diff_ci(old, new)
    verdict = "차이 보임" if d.excludes_zero() else "구분 안 됨"
    return text + f" | {d.mean:+.3f} [{d.low:+.3f}, {d.high:+.3f}] {verdict}"


COLUMNS = ("mrr@10", "hit@1", "recall@5")  # 대표 지표 둘 + Recall@5


def print_table(runs: list[tuple[str, dict]]) -> None:
    base = runs[0][1]
    heads = "".join(f" | {NAMES[m]} [95% 구간] | 차이 [95% 구간]"
                    for m in COLUMNS)
    print(f"| 설정 | 2장 문항 Recall@5{heads} |")
    print("|---|---|" + "---|---|" * len(COLUMNS))
    for label, run in runs:
        cells = " | ".join(cell(base, run, m) for m in COLUMNS)
        print(f"| {label} | {seed_mean(run)} | {cells} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="3장 실험을 평가 세트로")
    evalset_option(parser)
    args = parser.parse_args()
    items, meta = open_evalset(args.evalset)
    items = answerable(items)
    costs = CostLog(LOG_DIR / "costs.jsonl")
    chunks = split_chunks(read_docs(POLICY_DIR), PipelineConfig())
    with friendly_errors():
        variants = build_variants(items, chunks, costs)
    runs = []
    for label, name, queries, docs, llm in variants:
        rows = score_rows(items, retrieve(queries, docs, chunks), chunks)
        run = make_run(name, rows, meta, run_config(llm, PipelineConfig()))
        save_run(run)
        runs.append((label, run))
    print("\n".join(header(runs[0][1])[:1]))
    print_table(runs)
    print(f"[저장] runs/{meta['name']}/ 에 {len(runs)}개 실행")
    print("[비용] " + _cost_line(costs))


def _cost_line(costs: CostLog) -> str:
    s = costs.summary()
    return (f"API {s['api_calls']}회, 캐시 {s['cache_hits']}회, "
            f"추정 ${s['usd']:.6f}")


if __name__ == "__main__":
    main()
