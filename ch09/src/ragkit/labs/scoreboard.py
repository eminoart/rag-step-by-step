"""1부 최종 점수표: 검색 줄 + 답변 줄, v0 대 1부 최종(6장).

uv run python -m ragkit.labs.scoreboard

검색 줄은 4장 대표 지표(MRR@10·Hit@1), 답변 줄은 정답성·충실도를
먼저(결정 day5-8), 거절 정확도·인용 정확도를 함께 적는다. 모두 95%
구간(4장 부트스트랩)과 같은 문항끼리 짝지은 차이다. 채점 신뢰 칸은
두 채점기 일치도(labs.agreement, GPT 대비 κ, κ가 퇴화한 지표는
판단 보류)가 저장한 판단을 옮긴다.
"""

import json

from ragkit.config import ANSWER_MODEL, EMBED_DIM, EMBED_MODEL
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.eval.harness import answerable, score_rows
from ragkit.eval.report import RUNS_DIR
from ragkit.labs.answer_runs import Setup, prepare, print_costs
from ragkit.eval.answer_metrics import values
from ragkit.labs.grading import (
    METRIC_NAMES, answer_rows, diff, grade_all, judge_info, make_judge,
    rate,
)

SEARCH = {"mrr@10": "MRR@10", "hit@1": "Hit@1"}
ORDER = ("correct", "faithful", "refuse_no", "wrong_refuse", "cite_llm",
         "cite_rule")
RULE = ("refuse_no", "wrong_refuse", "cite_rule")  # 채점기 없이 규칙
JUDGED = {"correct": "correct", "faithful": "faith"}  # GPT와 견줌


def search_scores(setup: Setup) -> dict[str, list[float]]:
    items = answerable(setup.items)
    rankings = [setup.ranked[i.id] for i in items]
    rows = score_rows(items, rankings, setup.chunks)
    return {m: [r["scores"][m] for r in rows] for m in SEARCH}


def latest_status(evalset: str) -> dict | None:
    """가장 최근에 labs.agreement가 저장한 판단."""
    found = sorted((RUNS_DIR / evalset).glob("*-ch06-agreement.json"))
    if not found:
        return None
    return json.loads(found[-1].read_text("utf-8"))["result"]["status"]


def trust(metric: str, status: dict | None) -> str:
    if metric in RULE:
        return "규칙"
    if metric not in JUDGED:
        return "채점기(일치도 안 잼)"
    if status is None:
        return "일치도 대기"
    return status[JUDGED[metric]]


def search_line(name: str, scores: list[float]) -> str:
    ci = bootstrap_ci(scores)
    d = paired_diff_ci(scores, scores)  # 검색은 두 실행이 같다
    cell = f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"
    return (f"| 검색 | {name} | {len(scores)} | {cell} | {cell} | "
            f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}] | 규칙 |")


def main() -> None:
    setup = prepare()
    judge = make_judge(setup)
    rows = answer_rows(setup)
    grades = {run: grade_all(judge, setup, r) for run, r in rows.items()}
    v0, final = grades["v0"], grades["final"]
    info = judge_info(judge)
    status = latest_status(setup.meta["name"])
    print(f"[1부 최종 점수표] 평가 세트 {setup.meta['name']}"
          f"({setup.meta['status']}, 60문항: 답 있음 50·답 없음 10)")
    print(f"[모델] 임베딩 {EMBED_MODEL} {EMBED_DIM}차원, 청크 500/100, "
          f"상위 5개 · 답변 {ANSWER_MODEL} · 채점 {info['judge_model']} "
          f"{info['judge_prompt']}(해시 {info['judge_prompt_hash']})")
    print("| 줄 | 지표 | 문항 | v0(2장 프롬프트) | 1부 최종(③ 구조화 출력) "
          "| 차이(최종 − v0) | 채점 |")
    print("|---|---|---|---|---|---|---|")
    for metric, scores in search_scores(setup).items():
        print(search_line(SEARCH[metric], scores))
    for m in ORDER:
        print(f"| 답변 | {METRIC_NAMES[m]} | {len(values(final, m))} | "
              f"{rate(v0, m)} | {rate(final, m)} | {diff(v0, final, m)} "
              f"| {trust(m, status)} |")
    print("  점수 [95% 구간], 차이는 같은 문항끼리 짝지은 부트스트랩"
          "(1,000번·시드 0). 문항은 1부 최종에서 그 지표를 잰 수")
    print("  v0는 문장별 인용이 없어 인용 정확도가 없고, 충실도는 넣은 "
          "5개 청크 전체에 대조한다")
    if status is None:
        print("  [일치도 대기] 채점 칸의 '일치도 대기'는 "
              "labs.agreement를 먼저 돌리면 채워진다")
    else:
        print("  채점 칸: 보정 뒤 GPT 대비 κ로 낸 판단, κ가 퇴화한 "
              "지표는 판단 보류(사람 기준이 아니라 다른 회사 모델과의 "
              "일치도)")
    print(f"[실행일] 채점 {run_dates(judge)}(채점 캐시 기록 날짜)")
    print_costs(setup)


def run_dates(judge) -> str:
    """이 점수표에 쓴 채점 응답이 만들어진 날(UTC)."""
    days = sorted({r["created_at"][:10] for r in judge.llm.records.values()})
    return " ~ ".join(dict.fromkeys([days[0], days[-1]])) if days else "-"


if __name__ == "__main__":
    main()
