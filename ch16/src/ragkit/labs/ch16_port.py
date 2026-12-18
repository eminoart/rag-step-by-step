"""16장 1~3절: 직접 대 LangChain 기본값·맞춤, 숨은 기본값 사다리.

uv run python -m ragkit.labs.ch16_port

판정 규칙은 labs/ch16_rules.py(결과 전에 커밋). 캐시에 없는 칸만
API를 부르고(키 필요), 있으면 키 없이 0원으로 재생한다.
"""

from dataclasses import dataclass

from ragkit.eval.answer_metrics import interval
from ragkit.labs.ch16_cells import (
    PortRun, answer_usd, diffs, direct, fmt, port_run, spent,
)
from ragkit.labs.ch16_rules import (
    DEFAULT, DEFAULT_SETTINGS, DIAGNOSTIC, DIAGNOSTIC_SETTINGS,
    DIAGNOSTIC_STEP, DIRECT, JUDGED, TUNED, TUNED_SETTINGS, Step, ladder,
    made_difference, over_budget, run_diagnostic, run_ladder,
    same_already, verdict,
)
from ragkit.labs.fintech import Run, mean_ci, metric_values

NAMES = {"hit@1": "Hit@1", "mrr@10": "MRR@10", "recall@5": "Recall@5",
         "correct": "정답성", "faithful": "충실도",
         "refuse_no": "답 없음 거절률", "wrong_refuse": "답 있음 오거절률",
         "cite_rule": "인용 정확도(규칙)"}
SEARCH = ("hit@1", "mrr@10", "recall@5")
CELL_USD = 0.25  # 칸 하나 추정(답 76 + 정답성 67 + 충실도, 실행일 단가)


@dataclass
class Rung:
    """사다리 한 칸의 결과. 같음으로 건너뛰면 run이 None."""

    step: Step
    run: PortRun | None
    note: str = ""


@dataclass
class Result:
    base: Run
    default: PortRun
    tuned: PortRun
    rungs: list[Rung]
    verdict: str
    diagnostic: PortRun | None

    def runs(self) -> list:
        extra = [r.run for r in self.rungs if r.run is not None]
        extra += [self.diagnostic] if self.diagnostic else []
        return [self.base, self.default] + [
            r for r in extra if r is not self.tuned] + [self.tuned]


def evaluate() -> Result:
    """규칙(ch16_rules) 차례대로 칸을 돌린다(캐시에 있으면 재생)."""
    base = direct()
    tight = over_budget(0.0, CELL_USD * 9)
    default = port_run(DEFAULT, DEFAULT_SETTINGS, faith=not tight)
    first = diffs(base, default, JUDGED)
    rungs = climb(default) if run_ladder(first) else []
    tuned = rungs[-1].run if rungs else port_run(
        TUNED, TUNED_SETTINGS, faith=True)
    last = diffs(base, tuned, JUDGED)
    check = None
    if run_diagnostic(last):
        check = port_run(DIAGNOSTIC, DIAGNOSTIC_SETTINGS, faith=False)
    return Result(base, default, tuned, rungs, verdict(first, last),
                  check)


def climb(default) -> list[Rung]:
    """판정 ②: 사다리 1→7을 모두. 마지막 칸이 맞춤 칸."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    probe = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",
                                   google_api_key="replay-only")
    rungs = []
    for step, settings in ladder():
        if same_already(step, probe.temperature):
            rungs.append(Rung(step, None, "같음(Gemini 3 이상이면 "
                                          "LangChain도 보내지 않음)"))
            continue
        last = step.number == len(ladder())
        name = TUNED if last else f"{step.number} {step.name}"
        rungs.append(Rung(step, port_run(name, settings, faith=last)))
    return rungs


def main() -> None:
    print("[평가 세트] fintech-v1 76문항(답 있음 67·답 없음 9), "
          "답 gemini-3.5-flash-lite, 채점 judge-v2")
    result = evaluate()
    table(result.base, result.default, result.tuned)
    if result.rungs:
        ladder_table(result.default, result.rungs)
    print(f"→ 판정: {result.verdict}")
    if result.diagnostic:
        d = diffs(result.base, result.diagnostic, JUDGED)
        print(f"[진단(판정 밖)] {DIAGNOSTIC_STEP.ours}: 직접 대비 "
              + " · ".join(f"{NAMES[m]} {fmt(v)}" for m, v in d.items()))
    cost_lines(result)


def table(base, default, tuned) -> None:
    runs = (base, default, tuned)
    print(f"| 지표 | {DIRECT} | {DEFAULT} | {TUNED} | 기본값 − 직접 "
          "| 맞춤 − 직접 |")
    print("|---|---|---|---|---|---|")
    for m, label in NAMES.items():
        cells = [score(r, m) for r in runs]
        d = [pair(base, r, m) for r in (default, tuned)]
        print(f"| {label} | " + " | ".join(cells + d) + " |")
    print("  점수 [95% 구간], 차이는 같은 문항끼리 짝지은 부트스트랩"
          "(1,000번·시드 0). 판정 지표는 Hit@1·MRR@10·정답성")
    print(f"  답에 넣은 조각: 직접 5 · 기본값 {default.k} · 맞춤 {tuned.k}"
          f" / 검색 대상 조각: 직접 {len(base.chunks)} · 기본값 "
          f"{len(default.chunks)} · 맞춤 {len(tuned.chunks)}")


def score(run, metric: str) -> str:
    if metric in SEARCH:
        return mean_ci(list(metric_values(run, metric).values()))
    ci = interval(run.grades, metric)
    return "-" if ci is None else f"{ci.mean:.2f} [{ci.low:.2f}, " \
                                  f"{ci.high:.2f}]"


def pair(base, run, metric: str) -> str:
    a, b = metric_values(base, metric), metric_values(run, metric)
    if not any(i in a for i in b):
        return "-"
    return fmt(diffs(base, run, [metric])[metric])


def ladder_table(default, rungs: list[Rung]) -> None:
    print("[숨은 기본값 사다리] 앞 단계 위에 하나씩 우리 값으로")
    print("| 단계 | LangChain 기본 → 우리 값 | Hit@1 | MRR@10 | 정답성 "
          "| 앞 단계 대비 Hit@1 · MRR@10 · 정답성 | 차이를 만듦 |")
    print("|---|---|---|---|---|---|---|")
    prev = default
    for rung in rungs:
        step = rung.step
        head = f"| {step.number} {step.name} | {step.langchain} → " \
               f"{step.ours} |"
        if rung.run is None:
            print(f"{head} - | - | - | {rung.note} | - |")
            continue
        d = diffs(prev, rung.run, JUDGED)
        cells = " | ".join(score(rung.run, m) for m in JUDGED)
        moved = "예" if made_difference(d) else "아니요"
        print(f"{head} {cells} | "
              + " · ".join(fmt(d[m]) for m in JUDGED) + f" | {moved} |")
        prev = rung.run
    ran = sum(r.run is not None for r in rungs)
    print(f"  원인 좇은 단계 수: {ran}(같음으로 건너뜀 "
          f"{len(rungs) - ran})")


def cost_lines(result: Result) -> None:
    print("[질문당 답 생성 비용] 기록 토큰 × 실행일 단가(질문 임베딩·채점"
          " 뺌): " + " · ".join(
              f"{name} ${answer_usd(r):.6f}" for name, r in zip(
                  (DIRECT, DEFAULT, TUNED),
                  (result.base, result.default, result.tuned))))
    s = spent(result.runs())
    print(f"[비용] API {s['api']}회, 캐시 {s['cache']}회, "
          f"추정 ${s['usd']:.6f}")


if __name__ == "__main__":
    main()
