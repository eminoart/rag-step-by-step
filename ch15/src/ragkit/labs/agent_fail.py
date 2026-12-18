"""에이전트 실패 장면(15장): 실제로 나온 실패 하나를 골라 기록을 읽는다.

uv run python -m ragkit.labs.agent_fail

고르는 차례(pick, 결과를 보기 전에 정함). 두 에이전트 칸의 첫 바퀴에서
답 있는 문항 중 정답성이 틀린 것만 본다.
  1. 같은 검색어 되풀이로 멈춘 문항(outline의 가설 장면)
  2. 도구·모델 호출·누적 입력 상한에 걸린 문항
  3. 기본 RAG는 맞혔는데 에이전트가 틀린 문항, 도구 호출이 적은 것부터
     (일찍 멈춤)
같은 단계 안에서는 다중 홉 → 단일 홉, 칸 차례, 문항 id 차례.
"""

from ragkit.eval.answer_metrics import scores
from ragkit.labs import ch15_rules as rules
from ragkit.labs.agent_steps import AGENTS, repeat_events, show
from ragkit.labs.ch15_cells import all_runs, open_ch15
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.lawdocs import all_found, evidence_ids

LIMITS = (rules.TOOL_LIMIT, rules.MODEL_LIMIT, rules.TOKEN_LIMIT)


def correct(run, item_id: str) -> bool:
    return bool(scores(run.grades[item_id]).get("correct"))


def stage_of(r, base_ok: bool) -> int | None:
    if r.stop == rules.REPEATED or repeat_events(r):
        return 1
    if r.stop in LIMITS:
        return 2
    if base_ok:
        return 3
    return None


def pick(runs, details) -> list[tuple]:
    """(단계, 홉, 칸 차례, 문항 id, 칸 이름) 차례로 정렬한 후보."""
    by_name = {r.cell.name: r for r in runs}
    base = by_name[rules.BASELINE]
    found = []
    for order, name in enumerate(AGENTS):
        run = by_name[name]
        for item in run.items:
            if not item.answerable or correct(run, item.id):
                continue
            r = details[name][item.id].agent
            stage = stage_of(r, correct(base, item.id))
            if stage is None:
                continue
            hop = 0 if item.tags["type"] == "다중 홉" else 1
            tools = r.tool_calls if stage == 3 else 0
            found.append((stage, hop, tools, order, item.id, name))
    return sorted(found)


def main() -> None:
    ch = open_ch15()
    with friendly_errors():
        runs, details = all_runs(ch)
    found = pick(runs, details)
    stages = [f[0] for f in found]
    print("[후보] 되풀이 {} · 상한 {} · 기본 RAG만 맞힘 {}".format(
        stages.count(1), stages.count(2), stages.count(3)))
    if not found:
        print("고를 실패가 없습니다")
        return
    stage, _, _, _, item_id, name = found[0]
    item = next(i for i in ch.setup.items if i.id == item_id)
    r = details[name][item_id].agent
    print(f"[고른 문항] {item_id}({item.tags['type']}), {name}, 단계 "
          f"{stage}")
    print(f"  질문: {item.question}")
    print(f"  기대 답: {item.answer}")
    print(f"  근거 조문: {', '.join(evidence_ids(item))}")
    show(item_id, name, r)
    base = next(x for x in runs if x.cell.name == rules.BASELINE)
    print(f"  근거 전부 봄: 에이전트 {all_found(item, r.context):.0f}, "
          f"기본 RAG {all_found(item, base.contexts[item_id]):.0f}")
    grade = next(x for x in runs if x.cell.name == name).grades[item_id]
    print(f"  채점: {grade.verdict} — {grade.reason}")
    print_cost(ch.setup.log)


if __name__ == "__main__":
    main()
