"""15장 점수표와 판정: 검색 0번·1번·여러 번 중 무엇을 4부 기본으로.

uv run python -m ragkit.labs.ch15_verdict

labs.ch15_runs가 남긴 답·지연 기록을 재생해 칸마다 채점(judge-v2
정답성·충실도, 새 칸은 첫 바퀴 답)하고, 홉 태그별로 나눠 찍은 뒤
labs/ch15_rules.py에 결과 전에 고정한 규칙으로 판정한다. 그래프 1홉은
14장 판정을 옮겨 적기만 한다. 14장이 넘긴 다섯 문항과 비용 표,
4부 판단표에 쓸 숫자도 함께 찍는다.
"""

import json

import numpy as np

from ragkit.config import CACHE_DIR, JUDGE_MODEL
from ragkit.cost import CostEntry
from ragkit.eval.answer_metrics import scores
from ragkit.eval.bootstrap import paired_diff_ci
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import (
    JUDGE_CACHE, all_runs, check_new_traces, open_ch15,
)
from ragkit.labs.ch15_runs import (
    cached_usd, model_calls, p95_ms, per_question_usd,
)
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.graph_runs import CellRun, values
from ragkit.labs.graph_verdict import counts, interval
from ragkit.labs.ops import LATER, usd_of
from ragkit.obs import p50_p95

MULTI, SINGLE, NONE = "다중 홉", "단일 홉", "답 없음"
MARK = {True: "○", False: "×"}


def mean(run: CellRun, metric: str, kind: str) -> str:
    found = list(values(run, metric, kind).values())
    return "-" if not found else f"{sum(found) / len(found):.2f}"


def calls_per_question(run: CellRun) -> float:
    return float(np.mean([model_calls(t)[0] for t in run.traces]))


def score_table(runs: list[CellRun]) -> None:
    print("| 칸 | 다중 홉 근거 전부 회수 | 다중 홉 정답성 | 다중 홉 충실도"
          " | 단일 홉 근거 전부 회수 | 단일 홉 정답성 | 단일 홉 충실도 |"
          " 답 없음 거절률 | 답 모델 호출 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        cells = [mean(run, m, k) for k in (MULTI, SINGLE)
                 for m in ("found", "correct", "faithful")]
        print(f"| {run.cell.name} | " + " | ".join(cells)
              + f" | {mean(run, 'refuse_no', NONE)} | "
              f"{calls_per_question(run):.2f} |")


def diff(base: CellRun, new: CellRun, kind: str):
    a = values(base, "correct", kind)
    b = values(new, "correct", kind)
    both = [i for i in a if i in b]
    return paired_diff_ci([a[i] for i in both], [b[i] for i in both],
                          n_resamples=rules.N_RESAMPLES, seed=rules.SEED)


def candidate(base: CellRun, run: CellRun) -> rules.Candidate:
    return rules.Candidate(
        run.cell.name, diff(base, run, MULTI).low,
        diff(base, run, SINGLE).high, p95_ms(run), per_question_usd(run),
        p95_ms(base), per_question_usd(base))


def ci_text(ci) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"


def word(c: rules.Candidate) -> str:
    if c.name == rules.GRAPH:  # 14장 판정 그대로
        same = rules.checks(c) == rules.CH14_GRAPH_CHECKS
        return "14장 판정 옮겨 적음(못 넘음)" + ("" if same else " ※다름")
    return rules.label(c)


def verdict_table(runs: list[CellRun]) -> list[rules.Candidate]:
    base = runs[1]
    print(f"[기준선] {base.cell.name}: 정답성 다중 홉 "
          f"{interval(base, MULTI)}, 단일 홉 {interval(base, SINGLE)}, "
          f"p95 {p95_ms(base):,.0f}ms, 질문당 "
          f"${per_question_usd(base):.6f}")
    print("| 칸 | ① 다중 홉 정답성 차이 | ② 단일 홉 정답성 차이 | "
          "③ p95 추가 ms · 질문당 비용(배) | ①②③ | 판정 |")
    print("|---|---|---|---|---|---|")
    out = []
    for run in runs:
        if run is base:
            continue
        c = candidate(base, run)
        marks = "".join(MARK[v] for v in rules.checks(c).values())
        print(f"| {c.name} | {ci_text(diff(base, run, MULTI))} | "
              f"{ci_text(diff(base, run, SINGLE))} | "
              f"{c.p95_ms - c.base_p95_ms:+,.0f} · "
              f"{c.usd / c.base_usd:.2f}배 | {marks} | {word(c)} |")
        out.append(c)
    return out


def router_row(ch, runs: list[CellRun]) -> None:
    """보고용 라우터 칸(결정 12, 판정 밖). 기록이 없으면 건너뛴다."""
    from ragkit.labs import ch15_router as rt
    if not rt.RECORD.exists():
        return
    r = rt.routed(ch, runs, rt.router_llm(ch.setup.log, False))
    base = runs[1]
    diffs = []
    for kind in (MULTI, SINGLE):
        a = values(base, "correct", kind)
        b = rt.metric(runs, r.cells, "correct", kind)
        diffs.append(paired_diff_ci(
            [a[i] for i in a], [b[i] for i in a],
            n_resamples=rules.N_RESAMPLES, seed=rules.SEED))
    usd = float(np.mean(list(r.usd.values())))
    p95 = p50_p95(list(r.ms.values()))[1]
    c = rules.Candidate(rt.NAME, diffs[0].low, diffs[1].high, p95, usd,
                        p95_ms(base), per_question_usd(base))
    marks = "".join(MARK[v] for v in rules.checks(c).values())
    print(f"| {rt.NAME} | {ci_text(diffs[0])} | {ci_text(diffs[1])} | "
          f"{p95 - c.base_p95_ms:+,.0f} · {usd / c.base_usd:.2f}배 | "
          f"{marks} | 보고용(판정 밖) |")


# ---- 14장이 넘긴 다섯 문항

def handoff_table(runs: list[CellRun]) -> None:
    print("| 문항 | " + " | ".join(r.cell.name for r in runs) + " |")
    print("|---" * (len(runs) + 1) + "|")
    for item_id in rules.HANDOFF:
        marks = []
        for run in runs:
            s = scores(run.grades[item_id])
            marks.append("거절" if s.get("wrong_refuse") else
                         MARK[bool(s.get("correct"))])
        print(f"| {item_id} | " + " | ".join(marks) + " |")
    solved = {r.cell.name: sum(
        bool(scores(r.grades[i]).get("correct")) for i in rules.HANDOFF)
        for r in runs}
    print("  맞힌 수: " + ", ".join(f"{k} {v}/5" for k, v in
                                    solved.items()))


# ---- 비용

def cost_table(runs: list[CellRun]) -> None:
    base = per_question_usd(runs[1])
    print("| 칸 | 질문당 $(정가) | 기준선 대비 | 1,000번 $ | 캐시 반영 $ "
          "| p50 ms | p95 ms | 바퀴 |")
    print("|---|---|---|---|---|---|---|---|")
    for run in runs:
        usd = per_question_usd(run)
        cache = float(np.mean([cached_usd(t) for t in run.traces]))
        p50, p95 = p50_p95([t["ms"] for t in run.traces])
        laps = len(run.traces) // len(run.items)
        print(f"| {run.cell.name} | {usd:.6f} | {usd / base:.1f}배 | "
              f"{usd * 1000:.2f} | {cache:.6f} | {p50:,.0f} | "
              f"{p95:,.0f} | {laps} |")
    print("  답 모델 단가는 2027-01-01에도 그대로(gemini-3.5-flash-lite). "
          "바뀌는 것은 채점(gemini-3.8-flash)뿐")


def judge_cost() -> None:
    rows = [json.loads(line) for line in
            (CACHE_DIR / f"{JUDGE_CACHE}.jsonl").open(encoding="utf-8")]
    entries = [CostEntry("generate", r["model"], False, 0.0,
                         r["usage"]["input_tokens"],
                         r["usage"]["output_tokens"], 0.0)
               for r in rows]
    print(f"[채점 비용] 새 칸·위치 실험 {JUDGE_MODEL} {len(entries)}회, "
          f"${usd_of(entries):.6f}({LATER} 단가 "
          f"${usd_of(entries, LATER):.6f}). 질문당 비용에 넣지 않음")


# ---- 4부 판단표에 쓸 숫자

def part4_numbers(runs: list[CellRun]) -> None:
    kinds = [i.tags["type"] for i in runs[0].items]
    multi = kinds.count(MULTI)
    print(f"[4부 판단표] law-v1 다중 홉 비중 {multi}/{len(kinds)} = "
          f"{multi / len(kinds):.0%}(답 있는 문항 중 "
          f"{multi / (len(kinds) - kinds.count(NONE)):.0%})")
    base = runs[1]
    for run in runs:
        if run is base:
            continue
        gain = diff(base, run, MULTI).mean
        extra = per_question_usd(run) - per_question_usd(base)
        per_fix = "-" if gain <= 0 else f"${extra * 1000 / gain:,.2f}"
        print(f"  {run.cell.name}: 다중 홉 정답성 {gain:+.2f}, 질문당 "
              f"추가 ${extra:+.6f} → 다중 홉 1문항을 더 맞히는 데 "
              f"1,000번당 {per_fix}")


def main() -> None:
    ch = open_ch15()
    with friendly_errors():
        runs, _ = all_runs(ch)
    check_new_traces(runs, len(ch.setup.items))
    print(f"[평가 세트] {ch.setup.meta['name']} {len(ch.setup.items)}"
          f"문항({counts(ch.setup.items)}), 칸 {len(runs)}개, 모델 "
          f"{rules.MODEL}, 새 칸 채점은 {rules.SCORED_RUN + 1}바퀴 답")
    score_table(runs)
    print("  근거 전부 회수: 긴 문맥은 전문이라 1, 에이전트는 본 조문 기준. "
          "답 모델 호출은 질문당 평균(재시도 포함)")
    cands = verdict_table(runs)
    router_row(ch, runs)
    print("  차이는 후보 − 기준선, 같은 문항끼리 짝지은 부트스트랩"
          f"({rules.N_RESAMPLES:,}번·시드 {rules.SEED}). ① 아래 끝 > 0, "
          "② 위 끝 ≥ 0, ③ p95 추가 ≤ "
          f"{rules.LATENCY_ADD_MAX_MS:,.0f}ms 그리고 비용 ≤ "
          f"{rules.COST_RATIO_MAX:.0f}배(정가)")
    print("  Adaptive 라우터는 규칙(760ddc05) 확정 뒤 작가 결정(12일차 결정 "
          "12)으로 더한 칸이라 판정 밖. p95는 문항별 평균의 p95")
    print(f"→ 4부 기본: {rules.choose(cands)}")
    print("[14장이 넘긴 다섯 문항] 정답성(첫 바퀴)")
    handoff_table(runs)
    print("[비용·지연] 새 칸은 3바퀴 표본, 재생 칸은 14장 1바퀴")
    cost_table(runs)
    part4_numbers(runs)
    judge_cost()
    print_cost(ch.setup.log)


if __name__ == "__main__":
    main()
