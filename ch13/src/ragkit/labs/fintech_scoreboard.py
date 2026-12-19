"""7장 점수표: policy-v1 참고 줄 + 핀테크 기준선 사다리 ①~⑤.

uv run python -m ragkit.labs.fintech_scoreboard

① 1부 최종 그대로 → ② PDF 기본 추출 → ③ 표 직렬화·칸 나누기·잡음
지우기 → ④ 조항 구조 청킹 → ⑤ 최신 버전만 검색. 한 칸에 한 가지씩만
더한다. 채점은 모두 judge-v2(6장 동결)라 policy-v1 줄도 judge-v2로
다시 매겼다(6장 점수표의 judge-v1 값과 조금 다를 수 있다).
채점 칸은 labs.fintech_agreement가 저장한 판단을 옮긴다.
"""

import json

import numpy as np

from ragkit.eval.answer_metrics import values
from ragkit.eval.report import RUNS_DIR
from ragkit.labs.answer_runs import prepare
from ragkit.labs.fintech import (
    LADDER, answer_rate, answer_run, costs, grade_run, judge, mean_ci,
    metric_values, open_fintech, paired, print_cost, search_run, tagged,
)
from ragkit.labs.grading import FINAL, METRIC_NAMES, grade_all, run_variant
from ragkit.labs.scoreboard import search_scores as policy_search

SEARCH = {"mrr@10": "MRR@10", "hit@1": "Hit@1", "recall@5": "Recall@5"}
BIN = 0.02  # 1위 점수 분포 칸 너비
ORDER = ("correct", "faithful", "refuse_no", "wrong_refuse", "cite_rule")
RULE = ("refuse_no", "wrong_refuse", "cite_rule")
JUDGED = {"correct": "correct", "faithful": "faith"}
TAGS = ("표 근거", "조항 번호", "개정 충돌", "다중 홉")


def latest_status(evalset: str) -> dict | None:
    found = sorted((RUNS_DIR / evalset).glob("*-ch07-agreement.json"))
    if not found:
        return None
    return json.loads(found[-1].read_text("utf-8"))["result"]["status"]


def trust(metric: str, status: dict | None) -> str:
    if metric in RULE or metric in SEARCH:
        return "규칙"
    return "일치도 대기" if status is None else status[JUDGED[metric]]


def policy_row(log) -> dict[str, str]:
    """policy-v1 1부 최종(5장 답)을 judge-v2로 다시 채점한 참고 줄."""
    setup = prepare()
    grades = grade_all(judge(log), setup, run_variant(setup, FINAL))
    out = {m: mean_ci(v) for m, v in policy_search(setup).items()
           if m in SEARCH}
    out["recall@5"] = "-"  # 6장 점수표에 없던 칸
    for m in ORDER:
        out[m] = answer_rate(grades, m)
    return out


def main() -> None:
    items, meta = open_fintech()
    log = costs()
    jg = judge(log)
    runs = []
    for recipe in LADDER:
        run = search_run(recipe, items, log)
        answer_run(run)
        grade_run(jg, run)
        runs.append(run)
    status = latest_status(meta["name"])
    ref = policy_row(log)
    counts = meta["counts"]
    print(f"[7장 점수표] {meta['name']}({meta['status']}, "
          f"{counts['items']}문항: 답 있음 {counts['answerable']}·답 없음 "
          f"{counts['unanswerable']}), 채점 judge-v2")
    head = " | ".join(r.recipe.name[:1] for r in runs)
    print(f"| 지표 | policy-v1(참고) | {head} | ⑤ − ① | 채점 |")
    print("|---|---|" + "---|" * len(runs) + "---|---|")
    for m, name in SEARCH.items():
        cells = " | ".join(
            mean_ci(list(metric_values(r, m).values())) for r in runs)
        print(f"| {name} | {ref[m]} | {cells} | "
              f"{paired(runs[0], runs[-1], m)} | {trust(m, status)} |")
    for m in ORDER:
        cells = " | ".join(answer_rate(r.grades, m) for r in runs)
        print(f"| {METRIC_NAMES[m]} | {ref[m]} | {cells} | "
              f"{paired(runs[0], runs[-1], m)} | {trust(m, status)} |")
    print("  칸: " + " · ".join(r.recipe.name for r in runs))
    print("  점수 [95% 구간], 차이는 같은 문항끼리 짝지은 부트스트랩"
          "(1,000번·시드 0)")
    steps(runs)
    tags(runs, items)
    top1(runs[-1])
    if status is None:
        print("  [일치도 대기] labs.fintech_agreement를 먼저 돌리면 "
              "채점 칸이 채워진다")
    print_cost(log)


def steps(runs) -> None:
    """한 칸씩 더한 효과: 바로 앞 칸 대비 짝 차이."""
    print("[한 칸씩] 바로 앞 칸 대비 짝 차이: Recall@5 · 정답성")
    for before, after in zip(runs, runs[1:]):
        print(f"  {after.recipe.name}: "
              f"{paired(before, after, 'recall@5')} · "
              f"{paired(before, after, 'correct')}")


def tags(runs, items) -> None:
    print("[태그별 정답성]")
    print("| 태그 | 문항 | " + " | ".join(r.recipe.name[:1] for r in runs)
          + " |")
    print("|---|---|" + "---|" * len(runs))
    for tag in TAGS:
        ids = tagged(items, tag)
        cells = " | ".join(answer_rate(r.grades, "correct", ids)
                           for r in runs)
        print(f"| {tag} | {len(ids)} | {cells} |")


def top1(run) -> None:
    """1위 점수 분포: ■ 답 있음, □ 답 없음(1부 임계값을 다시 볼 자리)."""
    print(f"[1위 점수 분포] {run.recipe.name}")
    yes, no = (sorted(run.ranked[i.id][0].score for i in run.items
                      if i.answerable == flag) for flag in (True, False))
    low = np.floor(min(yes + no) / BIN) * BIN
    while low <= max(yes + no):
        a = sum(low <= s < low + BIN for s in yes)
        b = sum(low <= s < low + BIN for s in no)
        print(f"  {low:.2f}–{low + BIN:.2f} | {'■' * a:<16} {a:>2} | "
              f"{'□' * b:<8} {b}")
        low += BIN
    for name, s in (("답 있음", yes), ("답 없음", no)):
        print(f"  {name} {len(s)}: 최소 {s[0]:.3f}, 가운데 "
              f"{np.median(s):.3f}, 최대 {s[-1]:.3f}")
    refused = values(run.grades, "refuse_no")
    print(f"  답 없음 거절 {int(sum(refused))}/{len(refused)}")


if __name__ == "__main__":
    main()
