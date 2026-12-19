"""점수 거절과 LLM 거절: 검색 점수 임계값과 LLM 거절을 겹쳐 잰다(5장).

uv run python -m ragkit.labs.threshold

① 답 있음 50·답 없음 10의 1위 코사인 점수 분포
② 임계값을 0.005씩 올리며 거절·오거절 세기
③ 기준(답 있음 오거절 10% 이하에서 답 없음 거절이 가장 높은 값,
   결정 day5-4)으로 임계값 고르기. 이 데이터에서 고른 값이다.
④ 안마다 임계값만 / LLM만 / 겹침 세 칸
⑤ 같은 기준으로 1부 최종 설정 고르기, v0와 짝지은 차이
답은 다시 받지 않는다(labs.prompts의 LLM 답에 점수 거절을 겹쳐 계산).
"""

import numpy as np

from ragkit.eval.report import save_run
from ragkit.generate import PROMPTS, REFUSAL
from ragkit.labs.answer_runs import (
    NAMES, NOT_READ, Row, count, make_answer_run, paired, prepare,
    print_costs, rate, run_v0, run_variant, values, with_threshold,
)

MAX_WRONG = 0.10  # 답 있는 질문 오거절 상한(결정 day5-4)
GRID = np.round(np.arange(0.600, 0.8001, 0.005), 3)
BIN = 0.02  # 분포 막대 한 칸의 폭


def scores_of(setup, answerable: bool) -> list[float]:
    return sorted(setup.top1(i) for i in setup.items
                  if i.answerable == answerable)


def print_histogram(setup) -> None:
    """1위 점수 분포: ■ 답 있음, □ 답 없음."""
    yes, no = scores_of(setup, True), scores_of(setup, False)
    low = np.floor(min(yes + no) / BIN) * BIN
    while low <= max(yes + no):
        high = low + BIN
        a = sum(low <= s < high for s in yes)
        b = sum(low <= s < high for s in no)
        print(f"  {low:.2f}–{high:.2f} | {'■' * a:<14} {a:>2} | "
              f"{'□' * b:<5} {b}")
        low = high
    print(f"  답 있음 50: 최소 {yes[0]:.3f}, 가운데 {np.median(yes):.3f}, "
          f"최대 {yes[-1]:.3f}")
    print(f"  답 없음 10: 최소 {no[0]:.3f}, 가운데 {np.median(no):.3f}, "
          f"최대 {no[-1]:.3f}")


def scan(setup) -> list[tuple[float, int, int]]:
    """임계값마다 (값, 답 없음 거절 수, 답 있음 오거절 수)."""
    yes, no = scores_of(setup, True), scores_of(setup, False)
    return [(float(t), sum(s < t for s in no), sum(s < t for s in yes))
            for t in GRID]


def pick_threshold(rows: list[tuple[float, int, int]]) -> tuple:
    """오거절 10% 이하 중 답 없음 거절이 가장 많은 값(같으면 낮은 값)."""
    ok = [r for r in rows if r[2] <= MAX_WRONG * 50]
    return max(ok, key=lambda r: (r[1], -r[0]))


def print_scan(rows, chosen) -> None:
    """숫자가 바뀌는 곳만 찍는다. 기준을 넘은 뒤로는 두 줄과 답 없음
    10/10이 처음 되는 줄만."""
    print("| 임계값 | 답 없음 거절 | 답 있음 오거절 | 기준(오거절 ≤ 10%) |")
    print("|---|---|---|---|")
    last, over, full = None, 0, False
    for t, no, yes in rows:
        if (no, yes) == last:
            continue
        last = (no, yes)
        passed = yes <= MAX_WRONG * 50
        over += not passed
        first_full = no == 10 and not full
        full = full or no == 10
        if passed or over <= 2 or first_full:
            mark = " ← 고른 값" if t == chosen[0] else ""
            ok = "통과" if passed else "넘음"
            print(f"| {t:.3f} | {no}/10 | {yes}/50 | {ok}{mark} |")


def stage_note(rows) -> str:
    """겹침 칸에서 답 없음 문항을 어느 단계가 걸렀나."""
    no = [r for r in rows if not r.item.answerable and r.refused]
    score = sum(r.stage == "score" for r in no)
    return f"점수 {score}·LLM {len(no) - score}"


def cell(rows) -> str:
    return f"{count(rows, 'refuse_no')} · {count(rows, 'wrong_refuse')}"


def settings(setup, threshold: float) -> dict:
    """(안, 칸) → 문항별 결과. 임계값만 칸은 안과 관계없이 같다."""
    out = {}
    for variant in PROMPTS:
        llm_only = run_variant(setup, variant)
        both = with_threshold(setup, llm_only, threshold)
        out[(variant, "LLM만")] = llm_only
        out[(variant, "겹침")] = both
    out[("-", "임계값만")] = threshold_only(setup, threshold)
    return out


def threshold_only(setup, threshold: float) -> list[Row]:
    """점수 거절만: 점수가 낮으면 거절, 나머지는 답한 것으로 센다(답은 안 봄)."""
    rows = []
    for item in setup.items:
        no = setup.top1(item) < threshold
        rows.append(Row(item, REFUSAL if no else "", no,
                        "score" if no else None, NOT_READ))
    return rows


def print_columns(found: dict, threshold: float) -> None:
    only = found[("-", "임계값만")]
    print(f"| 안 | 임계값만({threshold:.3f}) | LLM만 | 겹침 |")
    print("|---|---|---|---|")
    for variant in PROMPTS:
        both = found[(variant, "겹침")]
        print(f"| {NAMES[variant]} | {cell(only)} | "
              f"{cell(found[(variant, 'LLM만')])} | {cell(both)} "
              f"({stage_note(both)}) |")
    print("  칸: 답 없음 거절 · 답 있음 오거절. 겹침 괄호는 답 없음 "
          "문항을 거른 단계")


def pick_final(found: dict):
    """오거절 10% 이하 중 답 없음 거절 → 적은 오거절 → 사실표 맞음 순."""
    def key(name):
        rows = found[name]
        return (sum(values(rows, "refuse_no")),
                -sum(values(rows, "wrong_refuse")),
                sum(values(rows, "fact_ok")))

    ok = [name for name, rows in found.items()
          if name[0] != "-" and
          np.mean(values(rows, "wrong_refuse")) <= MAX_WRONG]
    return max(ok, key=key)  # 같으면 앞의 것(PROMPTS 순서)


def print_final(setup, found: dict, final, threshold: float) -> None:
    variant, column = final
    rows = found[final]
    print(f"[1부 최종] {NAMES[variant]}, {column}"
          + (f"(임계값 {threshold:.3f})" if column == "겹침" else ""))
    for m, name in (("refuse_no", "답 없음 거절"),
                    ("wrong_refuse", "답 있음 오거절"),
                    ("fact_ok", "사실표 맞음")):
        print(f"  {name} {count(rows, m)} = {rate(rows, m)}")
    v0 = run_v0(setup)
    print("[v0 대비] 같은 문항끼리 짝지은 차이(최종 − v0) [95% 구간]")
    for m, name in (("refuse_no", "답 없음 거절"),
                    ("wrong_refuse", "답 있음 오거절"),
                    ("fact_ok", "사실표 맞음")):
        d = paired(v0, rows, m)
        print(f"  {name}: v0 {count(v0, m)} → {count(rows, m)}, "
              f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]")


def main() -> None:
    setup = prepare()
    print("[① 1위 점수 분포] 상위 1개 청크의 코사인 유사도")
    print_histogram(setup)
    rows = scan(setup)
    chosen = pick_threshold(rows)
    print("[② 임계값 훑기] 1위 점수가 임계값보다 낮으면 거절")
    print_scan(rows, chosen)
    t = chosen[0]
    print(f"[③ 고른 값] {t:.3f}: 답 없음 거절 {chosen[1]}/10, 답 있음 "
          f"오거절 {chosen[2]}/50 (이 데이터에서 고른 값)")
    found = settings(setup, t)
    print("[④ 세 칸] 같은 60문항, 답은 labs.prompts와 같음")
    print_columns(found, t)
    final = pick_final(found)
    print_final(setup, found, final, t)
    variant, column = final
    threshold = t if column == "겹침" else None
    run = make_answer_run(setup, "ch05-final", found[final], variant,
                          threshold)
    print(f"[저장] {save_run(run)}")
    print_costs(setup)


if __name__ == "__main__":
    main()
