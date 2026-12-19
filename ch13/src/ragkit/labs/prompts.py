"""프롬프트 안 넷을 60문항으로 잰다(5장, 6장 채점 전 임시 측정).

uv run python -m ragkit.labs.prompts

안마다 인용 형식 지킴(첫 시도·재시도 뒤), 답 없음 10문항 거절,
답 있음 50문항 오거절, 4장 사실표 판정(40문항)을 센다. 점수 거절 임계값은
쓰지 않는다(LLM만, 임계값은 labs.threshold). v0는 2장 프롬프트 답.
실행 기록은 runs/policy-v1/<실행일>-<이름>.json(문항별 답 포함).
"""

from collections import Counter

from ragkit.eval.report import save_run
from ragkit.generate import PROMPTS
from ragkit.labs.answer_runs import (
    K, NAMES, count, make_answer_run, paired, prepare, print_costs, rate,
    retries, run_v0, run_variant,
)

LABELS = ("맞음", "결론 어긋남", "틀림", "지어냄", "거절", "판정 불가")
RUN_NAMES = {"v0": "v0-answers"} | {v: f"ch05-{v}" for v in PROMPTS}


def count_table(results: dict) -> str:
    lines = ["| 안 | 형식 지킴(첫 시도) | 재시도 | 재시도 뒤 실패 | "
             "답 없음 거절 | 답 있음 오거절 | 사실표 맞음 |",
             "|---|---|---|---|---|---|---|"]
    for name, rows in results.items():
        failed = sum(1 for r in rows if r.answer and r.answer.problems)
        first = count(rows, "format_first")
        again = "-" if first == "-" else retries(rows)
        fail = "-" if first == "-" else failed
        lines.append(
            f"| {NAMES[name]} | {first} | {again} | {fail} | "
            f"{count(rows, 'refuse_no')} | {count(rows, 'wrong_refuse')} | "
            f"{count(rows, 'fact_ok')} |")
    return "\n".join(lines)


def rate_table(results: dict) -> str:
    metrics = ("format_first", "refuse_no", "wrong_refuse", "fact_ok")
    lines = ["| 안 | 형식 지킴 | 답 없음 거절 | 답 있음 오거절 "
             "| 사실표 맞음 |", "|---|---|---|---|---|"]
    for name, rows in results.items():
        cells = " | ".join(rate(rows, m) for m in metrics)
        lines.append(f"| {NAMES[name]} | {cells} |")
    return "\n".join(lines)


def label_line(rows) -> str:
    c = Counter(r.label for r in rows if r.item.answerable)
    return ", ".join(f"{k} {c[k]}" for k in LABELS if c[k])


def diff_table(results: dict) -> str:
    """v0와 같은 문항끼리 짝지은 차이(안 − v0)."""
    metrics = ("refuse_no", "wrong_refuse", "fact_ok")
    lines = ["| 안 − v0 | 답 없음 거절 | 답 있음 오거절 | 사실표 맞음 |",
             "|---|---|---|---|"]
    for name, rows in results.items():
        if name == "v0":
            continue
        cells = []
        for m in metrics:
            d = paired(results["v0"], rows, m)
            cells.append(f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]")
        lines.append(f"| {NAMES[name]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    setup = prepare()
    results = {"v0": run_v0(setup)}
    for variant in PROMPTS:
        results[variant] = run_variant(setup, variant)
    print(f"[평가 세트] {setup.meta['name']}: 60문항(답 있음 50, 답 없음 "
          f"10), 답변 gemini-3.5-flash-lite, 상위 {K}개, 임계값 없음")
    print(count_table(results))
    print("[95% 구간] 4장 부트스트랩(1,000번·시드 0)")
    print(rate_table(results))
    print("[사실표 판정] 답 있음 50문항")
    for name, rows in results.items():
        print(f"  {NAMES[name]}: {label_line(rows)}")
    print("[v0 대비] 같은 문항끼리 짝지은 차이 [95% 구간]")
    print(diff_table(results))
    for name, rows in results.items():
        prompt = "v0" if name == "v0" else name
        run = make_answer_run(setup, RUN_NAMES[name], rows, prompt, None)
        print(f"[저장] {save_run(run)}")
    print_costs(setup)


if __name__ == "__main__":
    main()
