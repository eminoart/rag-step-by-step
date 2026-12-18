"""Adaptive RAG 라우터 칸(15장, 보고용·판정 밖, 12일차 결정 12).

uv run python -m ragkit.labs.ch15_router            # 기록·캐시 재생
uv run python -m ragkit.labs.ch15_router --fresh    # 분류를 실제로(키)

질문마다 router.classify로 라벨(단순·다중 홉·답 없음)을 받아 기본 RAG
또는 에이전트 칸으로 보낸다. 답·채점은 이미 돈 칸의 것(첫 바퀴)을 그대로
쓰고, 새로 부르는 것은 분류 한 번뿐이다. 질문당 비용 = 분류 + 고른 칸의
그 문항 비용(트레이스 평균, 정가), 지연 = 분류 + 고른 칸의 그 문항 지연
(트레이스 평균).

이 칸은 ch15_rules.py(커밋 760ddc05)를 결과 전에 고정한 뒤 작가 결정으로
더했다. 판정 규칙에 넣지 않고 '항상 기본 RAG'·'항상 에이전트'와 나란히
보고만 한다.
"""

import argparse
from dataclasses import dataclass

import numpy as np

from ragkit.config import CACHE_DIR
from ragkit.eval.answer_metrics import scores
from ragkit.eval.bootstrap import paired_diff_ci
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import Remeasure, all_runs, open_ch15
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.graph_runs import CellRun
from ragkit.llm import GeminiLLM
from ragkit.obs import (
    Tracer, config_hash, p50_p95, question_hash, read_traces,
)
from ragkit.router import (
    LABELS, MULTI, NONE, ROUTER_PROMPT, SIMPLE, classify, route,
    router_config,
)

NAME = "Adaptive 라우터"
CACHE = "ch15-router"
RECORD = CACHE_DIR / "ch15-router-latency.jsonl"
EXPECT = {"단일 홉": SIMPLE, "다중 홉": MULTI, "답 없음": NONE}
NOTE = ("보고용(판정 밖): ch15_rules.py(760ddc05) 확정 뒤 작가 결정"
        "(12일차 결정 12)으로 더한 칸")


def config() -> str:
    return config_hash({"cell": NAME, "prompt": ROUTER_PROMPT})


def router_llm(log, fresh: bool):
    llm = cached_gemini(CACHE, GeminiLLM(gen_config=router_config()),
                        log)
    if fresh:  # 지연을 잴 때는 늘 부르고 새 답만 남긴다
        llm = Remeasure(llm.llm, llm.path, log)
    return llm


def measure(ch, llm) -> int:
    tracer = Tracer(RECORD)
    done = {t["q_sha"] for t in read_traces(RECORD)
            if t["status"] != "error"}  # 키 없음 등은 다시 잰다
    count = 0
    for item in ch.setup.items:
        if question_hash(item.question) in done:
            continue
        with tracer.trace(item.question, config(), "gemini") as t:
            with t.span("classify", ch.setup.log):
                classify(llm, item.question)
        count += 1
    return count


# ---- 재생

@dataclass
class Routed:
    labels: dict[str, str]  # 문항 id → 라벨
    cells: dict[str, str]  # 문항 id → 고른 칸
    usd: dict[str, float]  # 분류 + 고른 칸(정가)
    ms: dict[str, float]


def per_item(run: CellRun, key: str) -> dict[str, float]:
    """문항 해시 → 그 칸 트레이스 평균(usd 또는 ms)."""
    found: dict[str, list[float]] = {}
    for t in run.traces:
        found.setdefault(t["q_sha"], []).append(t[key])
    return {q: float(np.mean(v)) for q, v in found.items()}


def routed(ch, runs: list[CellRun], llm) -> Routed:
    by_name = {r.cell.name: r for r in runs}
    traces = {t["q_sha"]: t for t in read_traces(RECORD)
              if t["config"] == config() and t["status"] != "error"}
    if len(traces) != len(ch.setup.items):
        raise SystemExit(f"라우터 지연 기록이 모자랍니다: {RECORD}. "
                         "키를 넣고 --fresh")
    out = Routed({}, {}, {}, {})
    for item in ch.setup.items:
        q = question_hash(item.question)
        label = classify(llm, item.question)
        cell = route(label)
        out.labels[item.id], out.cells[item.id] = label, cell
        out.usd[item.id] = (traces[q]["usd"]
                            + per_item(by_name[cell], "usd")[q])
        out.ms[item.id] = (traces[q]["ms"]
                           + per_item(by_name[cell], "ms")[q])
    return out


def metric(runs, cells: dict[str, str], name: str, kind: str
           ) -> dict[str, float]:
    """문항마다 고른 칸의 지표(첫 바퀴 채점)."""
    by_name = {r.cell.name: r for r in runs}
    out = {}
    for item in runs[0].items:
        if item.tags["type"] != kind:
            continue
        s = scores(by_name[cells[item.id]].grades[item.id])
        if name in s:
            out[item.id] = s[name]
    return out


def confusion(items, labels: dict[str, str]) -> None:
    print("| 문항 유형 \\ 라벨 | " + " | ".join(LABELS) + " | 맞음 |")
    print("|---|---|---|---|---|")
    right = 0
    for kind, want in EXPECT.items():
        mine = [labels[i.id] for i in items if i.tags["type"] == kind]
        ok = mine.count(want)
        right += ok
        print(f"| {kind}({len(mine)}) | "
              + " | ".join(str(mine.count(lab)) for lab in LABELS)
              + f" | {ok}/{len(mine)} |")
    print(f"  분류 정확도 {right}/{len(items)} = {right / len(items):.0%}"
          "(단일 홉 → 단순으로 볼 때)")


def compare(runs, r: Routed) -> None:
    always = {name: {i.id: name for i in runs[0].items}
              for name in (rules.BASELINE, rules.AGENT)}
    rows = {f"항상 {k}": v for k, v in always.items()}
    rows[NAME] = r.cells
    by_name = {x.cell.name: x for x in runs}
    base = rows[f"항상 {rules.BASELINE}"]
    print("| 칸 | 다중 홉 정답성 | 단일 홉 정답성 | 답 없음 거절률 | "
          "다중 홉 차이(기본 RAG 대비) | 질문당 $(정가) | p50 ms | "
          "p95 ms |")
    print("|---|---|---|---|---|---|---|---|")
    for name, cells in rows.items():
        multi = metric(runs, cells, "correct", "다중 홉")
        single = metric(runs, cells, "correct", "단일 홉")
        refuse = metric(runs, cells, "refuse_no", "답 없음")
        b = metric(runs, base, "correct", "다중 홉")
        ci = paired_diff_ci([b[i] for i in b], [multi[i] for i in b],
                            n_resamples=rules.N_RESAMPLES,
                            seed=rules.SEED)
        usd, ms = cost(by_name, cells, r, name == NAME)
        p50, p95 = p50_p95(ms)
        print(f"| {name} | {mean(multi):.2f} | {mean(single):.2f} | "
              f"{mean(refuse):.2f} | {ci.mean:+.2f} [{ci.low:+.2f}, "
              f"{ci.high:+.2f}] | {np.mean(usd):.6f} | {p50:,.0f} | "
              f"{p95:,.0f} |")


def cost(by_name, cells, r: Routed, router: bool):
    """(문항별 비용, 문항별 지연). 바퀴가 여럿이면 문항마다 평균."""
    if router:
        return list(r.usd.values()), list(r.ms.values())
    run = by_name[next(iter(cells.values()))]
    return (list(per_item(run, "usd").values()),
            list(per_item(run, "ms").values()))


def mean(values: dict[str, float]) -> float:
    return sum(values.values()) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description="15장 라우터 칸")
    parser.add_argument("--fresh", action="store_true",
                        help="분류를 실제로 불러 지연을 잰다(키 필요)")
    args = parser.parse_args()
    ch = open_ch15()
    llm = router_llm(ch.setup.log, args.fresh)
    if args.fresh:
        with friendly_errors():
            n = measure(ch, llm)
        print(f"[측정] 분류 {n}회")
        if n == 0:
            print(f"[건너뜀] 이미 잰 기록이 있어 건너뜀: 다시 재려면 "
                  f"cache/{RECORD.name}을 다른 이름으로 옮긴 뒤 --fresh")
        print_cost(ch.setup.log)
        return
    print(f"[{NAME}] {NOTE}")
    with friendly_errors():
        runs, _ = all_runs(ch)
        r = routed(ch, runs, llm)
    items = ch.setup.items
    confusion(items, r.labels)
    sent = [r.cells[i.id] for i in items]
    print(f"[경로] 기본 RAG {sent.count(rules.BASELINE)}, 에이전트 "
          f"{sent.count(rules.AGENT)}문항")
    compare(runs, r)
    print("  답·채점은 고른 칸의 첫 바퀴 것. 비용·지연 = 분류 1회 + 고른 "
          "칸의 그 문항 평균(기본 RAG는 14장 1바퀴, 에이전트는 3바퀴). "
          "'항상' 줄도 문항마다 평균을 낸 뒤 p50·p95")
    print_cost(ch.setup.log)


if __name__ == "__main__":
    main()
