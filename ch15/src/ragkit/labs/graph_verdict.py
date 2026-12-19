"""14장 점수표와 판정: '다중 홉은 올리고 단일 홉은 잃지 않기'.

uv run python -m ragkit.labs.graph_verdict

labs.graph_runs가 남긴 답·지연 기록을 재생해 칸마다 채점(judge-v2
정답성·충실도)하고, 홉 태그별로 나눠 찍은 뒤 labs/graph_rules.py에
결과 전에 고정한 규칙으로 판정한다. 하이브리드는 보고만 한다.
"""

import json

from ragkit.config import CACHE_DIR, JUDGE_MODEL
from ragkit.cost import CostEntry
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.labs import graph_rules as rules
from ragkit.labs.fintech import print_cost
from ragkit.labs.graph_runs import (
    CellRun, check_traces, context_size, p95_ms, per_question_usd,
    run_all, values,
)
from ragkit.labs.lawdocs import JUDGE_CACHE, prepare
from ragkit.labs.ops import LATER, usd_of

MULTI, SINGLE, NONE = "다중 홉", "단일 홉", "답 없음"
MARK = {True: "○", False: "×"}


def mean(run: CellRun, metric: str, kind: str) -> str:
    found = list(values(run, metric, kind).values())
    return "-" if not found else f"{sum(found) / len(found):.2f}"


def counts(items) -> str:
    kinds = [i.tags["type"] for i in items]
    return ", ".join(f"{k} {kinds.count(k)}" for k in (MULTI, SINGLE, NONE))


def score_table(runs: list[CellRun]) -> None:
    print("| 칸 | 다중 홉 근거 전부 회수 | 다중 홉 정답성 | 다중 홉 충실도"
          " | 단일 홉 근거 전부 회수 | 단일 홉 정답성 | 단일 홉 충실도 |"
          " 답 없음 거절률 | 청크 수 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        cells = [mean(run, m, k) for k in (MULTI, SINGLE)
                 for m in ("found", "correct", "faithful")]
        print(f"| {run.cell.name} | " + " | ".join(cells)
              + f" | {mean(run, 'refuse_no', NONE)} | "
              f"{context_size(run)[0]:.1f} |")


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


def verdict_table(runs: list[CellRun]) -> list[rules.Candidate]:
    base = runs[0]
    print(f"[기준선] {base.cell.name}: 정답성 다중 홉 "
          f"{interval(base, MULTI)}, 단일 홉 {interval(base, SINGLE)}, "
          f"p95 {p95_ms(base):,.0f}ms, 질문당 "
          f"${per_question_usd(base):.6f}")
    print("| 칸 | ① 다중 홉 정답성 차이 | ② 단일 홉 정답성 차이 | "
          "③ p95 추가 ms · 질문당 비용(배) | ①②③ | 판정 |")
    print("|---|---|---|---|---|---|")
    out = []
    for run in runs[1:]:
        c = candidate(base, run)
        marks = rules.checks(c)
        word = "보고만" if run.cell.name == rules.REFERENCE else (
            "넘음" if rules.passes(c) else "못 넘음")
        print(f"| {c.name} | {ci_text(diff(base, run, MULTI))} | "
              f"{ci_text(diff(base, run, SINGLE))} | "
              f"{c.p95_ms - c.base_p95_ms:+,.0f} · "
              f"{c.usd / c.base_usd:.2f}배 | "
              + "".join(MARK[v] for v in marks.values()) + f" | {word} |")
        out.append(c)
    return out


def interval(run: CellRun, kind: str) -> str:
    ci = bootstrap_ci(list(values(run, "correct", kind).values()))
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def judge_cost() -> None:
    """채점 캐시의 레코드 = 처음 채점할 때 실제로 부른 요청(같은 요청은
    한 번만). 그 토큰으로 실행일·2027-01-01 단가 비용을 셈한다."""
    rows = [json.loads(line) for line in
            (CACHE_DIR / f"{JUDGE_CACHE}.jsonl").open(encoding="utf-8")]
    entries = [CostEntry("generate", r["model"], False, 0.0,
                         r["usage"]["input_tokens"],
                         r["usage"]["output_tokens"], 0.0)
               for r in rows]
    print(f"[채점 비용] {JUDGE_MODEL} {len(entries)}회, "
          f"${usd_of(entries):.6f}({LATER} 단가 "
          f"${usd_of(entries, LATER):.6f}). 질문당 비용에 넣지 않음")


def main() -> None:
    setup = prepare()
    runs = run_all(setup)
    check_traces(runs, len(setup.items))
    print(f"[평가 세트] {setup.meta['name']} {len(setup.items)}문항("
          f"{counts(setup.items)}), 칸 {len(runs)}개, k={rules.K}, 시작 "
          f"{rules.START_K}, 코사인 재선별 {rules.EXPAND_CAP}, 상한 "
          f"{rules.NAIVE_MAX}")
    score_table(runs)
    print("  근거 조문 전부 회수 = 근거 조문이 모두 컨텍스트에 들어옴(0/1). "
          "충실도는 답한 문항의 주장 중 뒷받침 비율")
    cands = verdict_table(runs)
    print("  차이는 후보 − 기준선, 같은 문항끼리 짝지은 부트스트랩"
          f"({rules.N_RESAMPLES:,}번·시드 {rules.SEED}). ① 아래 끝 > 0, "
          "② 위 끝 ≥ 0, ③ p95 추가 ≤ "
          f"{rules.LATENCY_ADD_MAX_MS:,.0f}ms 그리고 비용 ≤ "
          f"{rules.COST_RATIO_MAX:.0f}배")
    print(f"→ 4부 기본: {rules.choose(cands)}")
    judge_cost()
    print_cost(setup.log)


if __name__ == "__main__":
    main()
