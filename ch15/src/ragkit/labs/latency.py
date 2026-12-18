"""답 하나의 시간과 돈은 어디에 쓰이나(13장): 추적 기록으로 본다.

uv run python -m ragkit.labs.latency                     # 기록 재생
uv run python -m ragkit.labs.latency --fresh             # 다시 잼(키)
uv run python -m ragkit.labs.latency --provider openai   # 다른 공급자 기록

평가 세트 89문항을 RUNS바퀴 실제로 불러(응답 캐시 없이) 질문마다
트레이스 한 줄을 남긴다. 단계별(질의 임베딩·검색·생성)과 끝에서 끝까지
p50·p95, 질문당 비용(실행일 단가와 2027-01-01 단가)을 낸다. 지연은
네트워크·시간대에 따라 흔들려 기록으로 남기고 다시 보여 준다.
"""

import argparse
import json
import os
import time

import numpy as np

from ragkit.config import OLLAMA_DIGEST, OLLAMA_MODEL
from ragkit.cost import load_prices
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.ops import (
    LABEL, LATER, PROVIDERS, answerer, pipeline, record_path,
)
from ragkit.labs.ops_rules import LATENCY_BUDGET_MS, RUNS
from ragkit.labs.techdocs import prepare
from ragkit.llm import OllamaLLM
from ragkit.obs import Tracer, p50_p95, read_traces, stage, usd_on

STAGES = {"embed": "질의 임베딩", "search": "검색", "generate": "생성"}


def measure(provider: str) -> None:
    """89문항 × RUNS바퀴를 실제로 부른다. 첫 바퀴 답은 응답 캐시에도
    남겨 키 없이 정답성을 다시 매길 수 있게 한다(Gemini는 12장 답)."""
    setup = prepare()
    path = record_path(provider)
    tmp = path.with_suffix(".partial")
    tmp.unlink(missing_ok=True)
    tracer = Tracer(tmp)
    live = pipeline(setup, provider, tracer, live=True)
    warm_up(setup, provider)
    for run in range(1, RUNS + 1):
        if run == 1 and provider != "gemini":
            live.llm = answerer(provider, setup.log)
            live.llm.records = {}  # 늘 실제로 부르고 답은 덧붙여 남긴다
        else:
            live.llm = answerer(provider, setup.log, live=True)
        for item, vector in zip(setup.items, setup.queries):
            try:
                live.ask(item.question, vector)
            except Exception as e:  # 트레이스에 error로 남고 계속 간다
                print(f"  [오류] {type(e).__name__}", flush=True)
        print(f"  {run}바퀴 끝({len(tracer.rows)}줄)", flush=True)
    tmp.replace(path)
    print_cost(setup.log)


def warm_up(setup, provider: str) -> None:
    """연결·모델 적재 시간은 재지 않는다(Ollama는 첫 호출에 적재)."""
    if provider == "ollama":
        check_digest()
    warm = pipeline(setup, provider, Tracer(), live=True)
    item = setup.items[0]
    warm.ask(item.question, setup.queries[0])


def check_digest() -> None:
    """내려받은 모델이 책과 같은 다이제스트인가(태그는 움직인다)."""
    if OLLAMA_DIGEST not in OllamaLLM(OLLAMA_MODEL).digests():
        print("[주의] 내려받은 모델의 다이제스트가 책과 다릅니다. "
              "점수·지연이 달라질 수 있습니다")


# ---- 기록 보여 주기

def report(rows: list[dict], provider: str) -> None:
    runs = len(rows) // max(1, rows_per_run(rows))
    print(f"[환경] {LABEL[provider]}, 생성 모델 "
          f"{generate_model(rows)}, {rows_per_run(rows)}문항 × "
          f"{runs}바퀴 = {len(rows)}줄, 잰 날 {rows[0]['at'][:10]}, "
          f"CPU {os.cpu_count()}개(이 PC)")
    print("[한 줄 예] " + json.dumps(rows[0], ensure_ascii=False))
    stage_table(rows)
    by_run(rows)
    statuses(rows)
    cost_lines(rows)
    budget_line(rows)


def rows_per_run(rows: list[dict]) -> int:
    return len(rows) // RUNS if len(rows) % RUNS == 0 else len(rows)


def generate_model(rows: list[dict]) -> str:
    models = {stage(r, "generate").get("model") for r in rows}
    return ", ".join(sorted(m for m in models if m))


def stage_table(rows: list[dict]) -> None:
    total = np.mean([r["ms"] for r in rows])
    print("| 단계 | p50 ms | p95 ms | 평균 시간 몫 |")
    print("|---|---|---|---|")
    for name, label in STAGES.items():
        values = [stage(r, name)["ms"] for r in rows]
        p50, p95 = p50_p95(values)
        share = np.mean(values) / total
        print(f"| {label} | {p50:,.1f} | {p95:,.1f} | {share:.1%} |")
    p50, p95 = p50_p95([r["ms"] for r in rows])
    print(f"| 끝에서 끝까지 | {p50:,.1f} | {p95:,.1f} | 100% |")


def by_run(rows: list[dict]) -> None:
    n = rows_per_run(rows)
    parts = []
    for start in range(0, len(rows), n):
        p50, p95 = p50_p95([r["ms"] for r in rows[start:start + n]])
        parts.append(f"{start // n + 1}바퀴 {p50:,.0f}/{p95:,.0f}")
    print("[바퀴별 p50/p95 ms] " + " · ".join(parts))


def statuses(rows: list[dict]) -> None:
    names = {"answered": "답함", "refused": "거절", "check": "형식 실패",
             "error": "오류"}
    counts = {k: sum(r["status"] == k for r in rows) for k in names}
    retried = sum(stage(r, "generate").get("calls", 0) > 1 for r in rows)
    print("[상태] " + ", ".join(f"{names[k]} {v}"
                               for k, v in counts.items())
          + f" (생성을 다시 받은 질문 {retried})")


def per_question(rows: list[dict], on: str | None = None) -> float:
    prices = load_prices(on)
    return float(np.mean([usd_on(r, prices) for r in rows]))


def cost_lines(rows: list[dict]) -> None:
    now, later = per_question(rows), per_question(rows, LATER)
    embed = np.mean([stage(r, "embed")["usd"] for r in rows])
    gen = np.mean([stage(r, "generate")["usd"] for r in rows])
    tin = np.mean([stage(r, "generate").get("input_tokens", 0)
                   for r in rows])
    tout = np.mean([stage(r, "generate").get("output_tokens", 0)
                    for r in rows])
    print(f"[질문당 비용] 실행일 단가 ${now:.6f}(질의 임베딩 "
          f"${embed:.6f} + 생성 ${gen:.6f}), {LATER} 단가 "
          f"${later:.6f} / 1만 질문이면 ${now * 10_000:,.2f}")
    print(f"  생성 토큰 질문당 평균 입력 {tin:,.0f} · 출력 {tout:,.0f}"
          "(재시도 포함, 출력에 생각 토큰 포함). 채점 비용은 빼고 셈")
    costly(rows)


def costly(rows: list[dict]) -> None:
    """평균을 끌어올린 줄: 가장 비싼 한 줄과 그 몫."""
    usd = [r["usd"] for r in rows]
    top = rows[int(np.argmax(usd))]
    gen = stage(top, "generate")
    share = top["usd"] / sum(usd) if sum(usd) else 0.0
    print(f"  중앙값 ${np.median(usd):.6f}. 가장 비싼 줄 "
          f"{top['trace_id']} ${top['usd']:.6f}(생성 {gen['calls']}번, "
          f"출력 {gen['output_tokens']:,}토큰, {top['ms'] / 1000:,.1f}초)"
          f" = 전체 비용의 {share:.0%}")


def budget_line(rows: list[dict]) -> None:
    p95 = p50_p95([r["ms"] for r in rows])[1]
    word = "넘음" if p95 > LATENCY_BUDGET_MS else "안"
    print(f"[지연 예산] 끝에서 끝까지 p95 {p95:,.0f}ms, 예산 "
          f"{LATENCY_BUDGET_MS:,.0f}ms {word}(보고만, 판정에 쓰지 않음)")


def main() -> None:
    parser = argparse.ArgumentParser(description="추적 기록: 지연·비용")
    parser.add_argument("--provider", choices=PROVIDERS,
                        default="gemini")
    parser.add_argument("--fresh", action="store_true",
                        help="기록 대신 실제로 불러 다시 잰다(키 필요)")
    args = parser.parse_args()
    path = record_path(args.provider)
    if args.fresh:
        start = time.perf_counter()
        with friendly_errors():
            measure(args.provider)
        print(f"[측정] {time.perf_counter() - start:,.0f}초 걸림")
    rows = read_traces(path)
    if not rows:
        raise SystemExit(f"기록이 없습니다: {path}\n  키를 넣고 "
                         f"--provider {args.provider} --fresh로 잽니다")
    if not args.fresh:
        print(f"[기록] {path}에 저장된 트레이스를 다시 보여 줍니다. "
              "내 PC·키로 다시 재려면 --fresh")
    report(rows, args.provider)


if __name__ == "__main__":
    main()
