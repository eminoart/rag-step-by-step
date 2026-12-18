"""다섯 칸을 law-v1로 돌리고 지연·비용·호출 수를 본다(15장).

uv run python -m ragkit.labs.ch15_runs                  # 기록·캐시 재생
uv run python -m ragkit.labs.ch15_runs --fresh --run 1  # 실제로(키)

--fresh는 새 칸 셋(긴 문맥·에이전트·에이전트 + 그래프)을 law-v1
77문항마다 한 번씩 실제로 불러 잰다. 바퀴(--run 1~3)마다 따로 돌리고,
문항마다 세 칸을 차례로 돌려 시간대 차이가 한 칸에 몰리지 않게 한다.
이미 잰 문항은 건너뛰므로 끊겨도 같은 명령으로 이어 간다. 받은 답은
캐시에도 남아 재생 때 같은 답을 채점한다(첫 바퀴만).
기본 RAG·그래프 1홉은 14장 기록(바퀴 1번)을 재생한다.
"""

import argparse
import time

import numpy as np

from ragkit.config import ANSWER_MODEL
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import (
    CELL, RECORD, Ch15, all_runs, answer_one, check_new_traces,
    new_config, open_ch15, status_counts, traced_count,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.graph_runs import CellRun, context_size
from ragkit.labs.ops import status_of
from ragkit.obs import Tracer, p50_p95, read_traces


# ---- 실제로 불러 재기(--fresh)

def measure(ch: Ch15, run: int, limit: int | None) -> int:
    """바퀴 하나. 새로 잰 트레이스 수를 돌려준다."""
    log = ch.setup.log
    tracer = Tracer(RECORD)
    done = read_traces(RECORD)
    items = ch.setup.items[:limit] if limit else ch.setup.items
    count = 0
    for n, item in enumerate(items):
        for name in rules.NEW_CELLS:
            cell = CELL[name]
            config = new_config(cell)
            if traced_count(done, item, config) > run:
                continue
            ch.longs[run].records = {}  # 늘 실제로 부르고 덧붙인다
            ch.agent.records = {}
            with tracer.trace(item.question, config, "gemini") as t:
                r = answer_one(ch, cell, item, run,
                               lambda s: t.span(s, log))
                t.status = status_of(r.answer)
            count += 1
        if (n + 1) % 10 == 0:
            usd = log.summary()["usd"]
            print(f"  {n + 1}문항 끝(이번 실행 ${usd:.4f})", flush=True)
    return count


# ---- 칸별 숫자(트레이스)

def per_question_usd(run: CellRun) -> float:
    """질문당 비용(정가, 채점 뺌) = 트레이스 평균. 판정 ③에 쓴다."""
    return float(np.mean([t["usd"] for t in run.traces]))


def cached_usd(row: dict) -> float:
    """서버 암묵 캐시 입력을 캐시 단가로 셈한 값(보고만)."""
    saved = 0.0
    for s in row["spans"]:
        tokens = s.get("cached_tokens", 0)
        if tokens and s.get("model") == ANSWER_MODEL:
            saved += (rules.input_usd(tokens, 0)
                      - rules.input_usd(tokens, tokens, "캐시"))
    return row["usd"] - saved


def model_calls(row: dict) -> tuple[int, int]:
    """(답 모델 호출 수, 그 입력 토큰 합). 임베딩은 세지 않는다."""
    spans = [s for s in row["spans"] if s.get("model") == ANSWER_MODEL]
    return (sum(s["calls"] for s in spans),
            sum(s["input_tokens"] for s in spans))


def p95_ms(run: CellRun) -> float:
    return p50_p95([t["ms"] for t in run.traces])[1]


def table(runs: list[CellRun]) -> None:
    print("| 칸 | 검색 | 바퀴 | 답 모델 호출 | 입력 토큰 | p50 ms | "
          "p95 ms | 질문당 $(정가) | 캐시 반영 $ | "
          "답함·거절·형식 실패·오류 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        calls = [model_calls(t) for t in run.traces]
        p50, p95 = p50_p95([t["ms"] for t in run.traces])
        cache = np.mean([cached_usd(t) for t in run.traces])
        laps = len(run.traces) // len(run.items)
        print(f"| {run.cell.name} | {run.cell.searches} | {laps} | "
              f"{np.mean([c[0] for c in calls]):.2f} | "
              f"{np.mean([c[1] for c in calls]):,.0f} | {p50:,.0f} | "
              f"{p95:,.0f} | {per_question_usd(run):.6f} | "
              f"{cache:.6f} | {status_counts(run)} |")


def main() -> None:
    parser = argparse.ArgumentParser(description="15장 칸 돌리기")
    parser.add_argument("--fresh", action="store_true",
                        help="실제로 불러 지연·비용을 잰다(키 필요)")
    parser.add_argument("--run", type=int, default=1,
                        choices=range(1, rules.RUNS + 1),
                        help="몇 번째 바퀴를 잴까(--fresh)")
    parser.add_argument("--limit", type=int, default=None,
                        help="앞에서 N문항만(시험용)")
    args = parser.parse_args()
    ch = open_ch15(fresh=args.fresh)
    if args.fresh:
        start = time.perf_counter()
        with friendly_errors():
            n = measure(ch, args.run - 1, args.limit)
        print(f"[측정] {args.run}바퀴 {n}줄, "
              f"{time.perf_counter() - start:,.0f}초 걸림")
        if n == 0:
            print(f"[건너뜀] 이미 잰 기록이 있어 건너뜀: 다시 재려면 "
                  f"cache/{RECORD.name}을 다른 이름으로 옮긴 뒤 "
                  "--fresh --run 1~3")
        print_cost(ch.setup.log)
        return
    print(f"[기록] {RECORD}의 트레이스를 다시 보여 줍니다. 다시 재려면 "
          "--fresh --run 1~3")
    with friendly_errors():
        runs, _ = all_runs(ch, grade=False)
    check_new_traces(runs, len(ch.setup.items))
    rows = read_traces(RECORD)
    print(f"[환경] law-v1 {len(ch.setup.items)}문항, 새 칸 "
          f"{len(rules.NEW_CELLS)}개 × {rules.RUNS}바퀴 = {len(rows)}줄"
          f"(잰 날 {rows[0]['at'][:10]}), 기본 RAG·그래프 1홉은 14장 "
          f"기록 {rules.CH14_RUNS}바퀴")
    print(f"[긴 문맥] 조문 {len(ch.articles)}개, 조각 글자 "
          f"{context_size(runs[0])[1]:,.0f}자")
    table(runs)
    print("  답 모델 호출·입력 토큰은 질문당 평균(임베딩 빼고, 형식 검사 "
          "재시도 포함). 캐시 반영 $는 서버 암묵 캐시 입력을 "
          f"${rules.CACHE_INPUT_USD}/100만 토큰으로 셈한 값(보고만)")
    print_cost(ch.setup.log)


if __name__ == "__main__":
    main()
