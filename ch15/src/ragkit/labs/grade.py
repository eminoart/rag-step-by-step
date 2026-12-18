"""채점기 1차: 5장의 v0 답과 1부 최종 답 60문항을 LLM으로 채점한다(6장).

uv run python -m ragkit.labs.grade

지표 넷(정답성·충실도·거절 정확도·인용 정확도)을 v0와 ③ 1부 최종에
매기고, 같은 문항끼리 짝지은 차이를 낸다. 4장 사실표 판정과 채점기
판정이 어긋난 문항, 4장이 넘긴 q04·q06의 채점 이유도 찍는다.
실행 기록: runs/policy-v1/<실행일>-ch06-judge-<v0|final>.json
"""

from ragkit.config import ANSWER_MODEL
from ragkit.eval.judge import CORRECT
from ragkit.eval.report import save_run
from ragkit.labs.answer_runs import prepare, print_costs
from ragkit.labs.grading import (
    METRIC_NAMES, RUNS, answer_rows, count, diff, grade_all, judge_info,
    make_judge, make_judge_run, rate,
)

STORY = ("q04", "q06")  # 4장이 '검색은 맞았는데 답이 틀렸다'로 넘긴 문항


def score_table(grades: dict) -> str:
    v0, final = grades["v0"], grades["final"]
    lines = ["| 지표 | v0 | ③ 1부 최종 | 차이(최종 − v0) |",
             "|---|---|---|---|"]
    for metric, name in METRIC_NAMES.items():
        cells = [f"{count(g, metric)} = {rate(g, metric)}"
                 if rate(g, metric) != "-" else "-" for g in (v0, final)]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} | "
                     f"{diff(v0, final, metric)} |")
    return "\n".join(lines)


def fact_compare(rows, grades) -> list[str]:
    """4장 사실표 판정(규칙)과 채점기 정답성이 어긋난 문항."""
    both = [(r, g) for r, g in zip(rows, grades)
            if r.item.answerable and r.item.facts and not r.refused]
    judge_only = [r.item.id for r, g in both
                  if g.verdict == CORRECT and r.label != "맞음"]
    fact_only = [r.item.id for r, g in both
                 if g.verdict != CORRECT and r.label == "맞음"]
    same = len(both) - len(judge_only) - len(fact_only)
    return [f"  사실표 키가 있는 {len(both)}문항 중 같은 판정 {same}",
            f"  채점기만 맞음: {', '.join(judge_only) or '없음'}",
            f"  사실표만 맞음: {', '.join(fact_only) or '없음'}"]


def story_lines(rows: dict, grades: dict) -> list[str]:
    lines = []
    for qid in STORY:
        for run in ("v0", "final"):
            row = next(r for r in rows[run] if r.item.id == qid)
            g = next(g for g in grades[run] if g.id == qid)
            lines.append(f"  {qid} {RUNS[run]}: 사실표 {row.label} / "
                         f"채점기 {g.verdict}")
            lines.append(f"      답: {' '.join(row.text.split())[:70]}")
            lines.append(f"      이유: {g.reason}")
    return lines


def main() -> None:
    setup = prepare()
    judge = make_judge(setup)
    rows = answer_rows(setup)
    grades = {run: grade_all(judge, setup, r) for run, r in rows.items()}
    info = judge_info(judge)
    print(f"[채점] 답변 {ANSWER_MODEL} → 채점 {info['judge_model']}, "
          f"{info['judge_prompt']}(해시 {info['judge_prompt_hash']}), "
          f"{setup.meta['name']} 60문항")
    print(score_table(grades))
    print("  칸: 맞은 수/문항 수 = 평균 [95% 구간], 충실도·인용은 문항별 "
          "비율의 평균")
    print("[사실표와 견주기] 4장 규칙 판정 대 채점기 정답성(③ 1부 최종)")
    print("\n".join(fact_compare(rows["final"], grades["final"])))
    print("[q04·q06] 채점기 판정과 이유")
    print("\n".join(story_lines(rows, grades)))
    print(f"[채점 실패] JSON을 두 번 못 읽은 채점 {judge.failures}회")
    for run in ("v0", "final"):
        record = make_judge_run(setup, f"ch06-judge-{run}", rows[run],
                                grades[run], judge)
        print(f"[저장] {save_run(record)}")
    print_costs(setup)


if __name__ == "__main__":
    main()
