"""근거 위치 실험(15장, 보고만): 근거 조문을 맨 앞·가운데·맨 끝에.

uv run python -m ragkit.labs.position

5장에서 넘겨받은 질문 '긴 문맥에서 근거가 가운데 있으면 놓치나'
(Lost in the Middle)를 우리 법령·우리 모델로 다시 잰다. 답 있는 단일
홉 문항마다 근거 조문 하나만 긴 문맥 묶음(223조문)의 맨 앞·정가운데·
맨 끝으로 옮기고 나머지는 원래 차례 그대로 둔다. 정답성만 채점한다.
판정에는 넣지 않는다.

문항 수는 처음 돌릴 때 예산 규칙(ch15_rules.position_size)으로 정해
cache/ch15-position-plan.json에 남긴다. 그 뒤로는 그 값을 쓴다. 끝까지
돌면 같은 파일에 "done": true를 더한다.
"""

import json

import numpy as np

from ragkit.config import CACHE_DIR, LOG_DIR
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import JUDGE_CACHE, RECORD, open_ch15
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import answer_llm, judge, print_cost
from ragkit.labs.ops import correct
from ragkit.longctx import answer_long, reorder
from ragkit.obs import read_traces

PLAN = CACHE_DIR / "ch15-position-plan.json"
POSITION_CACHE = "ch15-position"
JUDGE_ONE = 0.0007  # 정답성 채점 한 번 추정(14장 실측 평균 근처)


def spent_usd() -> float:
    """이 PC에서 지금까지 실제로 쓴 돈(logs/costs.jsonl)."""
    path = LOG_DIR / "costs.jsonl"
    if not path.exists():
        return 0.0
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return sum(r["usd"] for r in rows if not r["cached"])


def long_usd() -> float:
    """긴 문맥 한 번의 실측 비용(트레이스 평균)."""
    rows = [t["usd"] for t in read_traces(RECORD)
            if t["spans"][0]["name"] == "generate"
            and t["status"] != "error"]
    return float(np.mean(rows))


def left_usd(n_items: int) -> float:
    """아직 안 잰 바퀴의 추정 비용(잰 트레이스 평균 × 남은 줄)."""
    rows = read_traces(RECORD)
    want = n_items * len(rules.NEW_CELLS) * rules.RUNS
    return max(0, want - len(rows)) * float(np.mean([t["usd"]
                                                     for t in rows]))


def plan(n_single: int, n_items: int) -> dict:
    """처음 한 번 정하고 남긴다(재생 때는 남긴 값)."""
    if PLAN.exists():
        return json.loads(PLAN.read_text("utf-8"))
    spent = spent_usd() + left_usd(n_items)
    per_call = long_usd() + JUDGE_ONE
    n = min(rules.position_size(spent, per_call), n_single)
    out = {"items": n, "spent_usd": round(spent, 4),
           "per_call_usd": round(per_call, 6),
           "budget_usd": rules.BUDGET_USD}
    PLAN.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                    "utf-8")
    return out


def main() -> None:
    ch = open_ch15()
    single = [i for i in ch.setup.items
              if i.tags["type"] == "단일 홉" and i.answerable]
    decided = plan(len(single), len(ch.setup.items))
    if decided["items"] == 0:
        raise SystemExit("예산이 모자라 위치 실험을 돌리지 않습니다"
                         f"({PLAN}). 작가에게 알립니다")
    ids = rules.seeded_subset([i.id for i in single], decided["items"])
    items = [i for i in single if i.id in ids]
    order = [h.chunk.doc_id for h in ch.articles]
    llm = answer_llm(ch.setup.log, POSITION_CACHE)
    jg = judge(ch.setup.log, JUDGE_CACHE, ())
    natural = answer_llm(ch.setup.log, "ch15-long-1")
    got = {where: [] for where in rules.POSITIONS}
    got["원래 자리"], spots = [], []
    with friendly_errors():
        for item in items:
            target = item.tags["articles"][0]
            spots.append(order.index(target) / (len(order) - 1))
            for where in rules.POSITIONS:
                hits = reorder(ch.articles, rules.place(order, target,
                                                         where))
                a = answer_long(llm, item.question, hits, ch.titles())
                got[where].append(correct(jg, item, a))
            a = answer_long(natural, item.question, ch.articles,
                            ch.titles())
            got["원래 자리"].append(correct(jg, item, a))
    report(decided, items, got, spots)
    if not decided.get("done"):  # 끝까지 돈 뒤에만 표시(재생 테스트가 봄)
        PLAN.write_text(json.dumps(decided | {"done": True},
                                   ensure_ascii=False, indent=1) + "\n",
                        "utf-8")
    print_cost(ch.setup.log)


def report(decided, items, got, spots) -> None:
    print(f"[계획] 답 있는 단일 홉 {decided['items']}문항 × 위치 "
          f"{len(rules.POSITIONS)}칸(예산 ${decided['budget_usd']:.0f}, "
          f"정할 때 쓴 돈 + 남은 추정 ${decided['spent_usd']:.2f}, 한 번 추정 "
          f"${decided['per_call_usd']:.4f})")
    print(f"[묶음] 조문 223개 중 근거 조문의 원래 자리: 앞 1/3 "
          f"{sum(s < 1 / 3 for s in spots)}, 가운데 1/3 "
          f"{sum(1 / 3 <= s < 2 / 3 for s in spots)}, 뒤 1/3 "
          f"{sum(s >= 2 / 3 for s in spots)}문항")
    print("| 근거 위치 | 정답성 | 95% 구간 | 맨 앞 대비 짝 차이 |")
    print("|---|---|---|---|")
    first = got[rules.POSITIONS[0]]
    for where, marks in got.items():
        ci = bootstrap_ci(marks)
        d = "-" if where == rules.POSITIONS[0] else ci_text(
            paired_diff_ci(first, marks, n_resamples=rules.N_RESAMPLES,
                           seed=rules.SEED))
        print(f"| {where} | {ci.mean:.2f} | [{ci.low:.2f}, "
              f"{ci.high:.2f}] | {d} |")
    print("  '원래 자리'는 긴 문맥 칸 첫 바퀴 답(법 → 영 → 규칙 차례) "
          "그대로. 정답성만, 판정에 넣지 않음")


def ci_text(ci) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"


if __name__ == "__main__":
    main()
