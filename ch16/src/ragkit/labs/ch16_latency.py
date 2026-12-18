"""16장 질문당 지연(보고만): 직접 대 LangChain 맞춤, 문항마다 번갈아.

uv run python -m ragkit.labs.ch16_latency           # 기록 재생(키 불필요)
uv run python -m ragkit.labs.ch16_latency --fresh   # 다시 잼(키, 약 $0.1)

질문 임베딩 → 검색 → 답(형식 검사 포함)까지 끝에서 끝까지 잰다.
응답 캐시를 쓰지 않고 실제로 부른다(색인은 캐시에서 미리 만든다).
같은 시간대에 재려고 짝수 문항은 직접 먼저, 홀수 문항은 맞춤 먼저.
답은 채점하지 않는다(점수는 ch16_port). 기록에 질문 원문은 남기지
않고 지문(sha256 앞 16자리)만 남긴다.
"""

import argparse
import json
import time
from datetime import datetime, timezone

import numpy as np

from ragkit.config import CACHE_DIR, EMBED_MODEL, read_api_key
from ragkit.cost import CostLog
from ragkit.eval.harness import retrieve
from ragkit.generate import ANSWER_SCHEMA, answer_with_citations, gen_config
from ragkit.labs.ch16_cells import (
    ANSWER_CACHE, EMBED_CACHE, framework_errors, need_framework,
)
from ragkit.labs.ch16_rules import (
    ANSWER_MODEL, DIRECT, TUNED, TUNED_SETTINGS,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import (
    FINAL, K, LATEST, costs, open_fintech, read_docs, search_run,
)
from ragkit.llm import GeminiLLM, Usage, add_task_prefix
from ragkit.obs import p50_p95, question_hash
from ragkit.search import normalize

RECORD = CACHE_DIR / "ch16-latency.jsonl"
CELLS = (DIRECT, TUNED)


class LiveLLM:
    """캐시 없이 부르는 Gemini(answer_with_citations가 부르는 모양)."""

    provider = "gemini"

    def __init__(self, log: CostLog):
        self.llm = GeminiLLM(gen_config=gen_config(FINAL))
        self.gen_config = self.llm.gen_config
        self.log = log
        self.usd = 0.0

    def generate(self, prompt, *, system=None, attempt=0):
        result = self.llm.generate(prompt, system=system)
        self.usd += self.log.add("generate", ANSWER_MODEL, result.usage,
                                 cached=False, seconds=0.0).usd
        return result


def direct_asker(log: CostLog):
    run = search_run(LATEST, open_fintech()[0], log)  # 색인은 캐시에서
    embedder, live = GeminiLLM(), LiveLLM(log)

    def ask(question: str) -> float:
        live.usd = 0.0
        found = embedder.embed([question], task="query")
        vector = normalize(np.array(found.vectors))
        hits = retrieve(vector, run.vectors, run.chunks, K)[0]
        answer_with_citations(live, FINAL, question, hits, run.titles())
        return live.usd + log.add("embed", EMBED_MODEL, found.usage,
                                  cached=False, seconds=0.0).usd
    return ask


def port_asker(log: CostLog):
    """맞춤 칸: 색인은 캐시에서, 질문 임베딩·답은 캐시 없이."""
    chain = need_framework()
    from langchain_core.callbacks import get_usage_metadata_callback
    from langchain_google_genai import ChatGoogleGenerativeAI

    from ragkit.framework_port.chat import JsonlChatCache
    from ragkit.framework_port.embeddings import (
        CachedEmbeddings, estimated,
    )

    port = chain.build(TUNED_SETTINGS, read_docs(LATEST),
                       CachedEmbeddings(EMBED_CACHE, log, prefix=True),
                       JsonlChatCache(ANSWER_CACHE, log))
    port.store.embedding = live_queries()
    model = ChatGoogleGenerativeAI(model=ANSWER_MODEL, cache=False,
                                   google_api_key=read_api_key(),
                                   temperature=None)
    port.model = model.with_structured_output(ANSWER_SCHEMA,
                                              include_raw=True)

    def ask(question: str) -> float:
        with get_usage_metadata_callback() as seen:
            port.answer(question, port.search(question))
        usd = log.add("embed", EMBED_MODEL, estimated(question),
                      cached=False, seconds=0.0).usd
        for meta in seen.usage_metadata.values():
            usage = Usage(meta["input_tokens"], meta["output_tokens"])
            usd += log.add("generate", ANSWER_MODEL, usage,
                           cached=False, seconds=0.0).usd
        return usd
    return ask


def live_queries():
    """질문만 캐시 없이 임베딩한다(우리 접두어를 붙여)."""
    from langchain_core.embeddings import Embeddings
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    class Live(Embeddings):
        inner = GoogleGenerativeAIEmbeddings(
            model=EMBED_MODEL, google_api_key=read_api_key())

        def embed_query(self, text):
            return self.inner.embed_query(add_task_prefix(text, "query"))

        def embed_documents(self, texts):
            raise NotImplementedError("색인은 캐시에서 만든다")
    return Live()


def measure() -> None:
    log = costs()
    items, _ = open_fintech()
    with friendly_errors(), framework_errors():
        askers = {DIRECT: direct_asker(log), TUNED: port_asker(log)}
        for cell in CELLS:  # 연결 준비 시간은 재지 않는다
            askers[cell](items[0].question)
        rows = []
        for n, item in enumerate(items):
            order = CELLS if n % 2 == 0 else CELLS[::-1]
            for cell in order:
                rows.append(timed(askers[cell], cell, item.question))
            print(f"  {n + 1}/{len(items)}", end="\r", flush=True)
    RECORD.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                              for r in rows), "utf-8")
    print(f"\n[측정] {len(rows)}줄 → {RECORD}")


def timed(ask, cell: str, question: str) -> dict:
    start = time.perf_counter()
    status, usd = "ok", 0.0
    try:
        usd = ask(question)
    except Exception as e:  # 기록에 남기고 계속 간다
        status = f"error:{type(e).__name__}"
    ms = (time.perf_counter() - start) * 1000
    return {"q_sha": question_hash(question), "cell": cell,
            "ms": round(ms, 1), "usd": round(usd, 7), "status": status,
            "at": datetime.now(timezone.utc).isoformat(
                timespec="seconds")}


def report() -> None:
    if not RECORD.exists():
        raise SystemExit(f"지연 기록이 없습니다: {RECORD}\n"
                         "  키를 넣고 --fresh로 먼저 재세요.")
    rows = [json.loads(line) for line in
            RECORD.read_text("utf-8").splitlines() if line.strip()]
    print(f"[기록] {RECORD}, {len(rows)}줄, 잰 날 {rows[0]['at'][:10]}")
    print("| 칸 | 문항 | 오류 | p50 ms | p95 ms | 질문당 $ |")
    print("|---|---|---|---|---|---|")
    for cell in CELLS:
        mine = [r for r in rows if r["cell"] == cell]
        ok = [r for r in mine if r["status"] == "ok"]
        p50, p95 = p50_p95([r["ms"] for r in ok])
        usd = sum(r["usd"] for r in ok) / len(ok)
        print(f"| {cell} | {len(mine)} | {len(mine) - len(ok)} | "
              f"{p50:,.0f} | {p95:,.0f} | {usd:.6f} |")
    print("  끝에서 끝까지(질문 임베딩 → 검색 → 답·형식 검사), 응답 "
          "캐시 없이. 문항마다 두 칸을 번갈아 먼저 불렀다. 보고만")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true",
                        help="키로 다시 잰다(약 $0.1)")
    if parser.parse_args().fresh:
        measure()
    report()


if __name__ == "__main__":
    main()
