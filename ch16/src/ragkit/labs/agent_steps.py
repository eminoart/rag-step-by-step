"""에이전트 실행 기록 보기(15장): 무엇을 몇 번 부르고 왜 멈췄나.

uv run python -m ragkit.labs.agent_steps             # 두 칸 요약
uv run python -m ragkit.labs.agent_steps --id l061   # 한 문항 자세히

캐시를 재생하므로 키가 없어도 같은 경로가 그대로 다시 나온다(첫 바퀴).
채점은 경로가 아니라 최종 답과 인용으로 한다. 이 기록은 실패를 읽을
때만 쓴다.
"""

import argparse
from collections import Counter

from ragkit.agent import AgentResult
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import CELL, Ch15, answer_one, open_ch15
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost

AGENTS = (rules.AGENT, rules.AGENT_GRAPH)


def results(ch: Ch15, name: str) -> dict[str, AgentResult]:
    cell = CELL[name]
    return {i.id: answer_one(ch, cell, i, rules.SCORED_RUN).agent
            for i in ch.setup.items}


def repeat_events(r: AgentResult) -> int:
    return sum(s.note.startswith("되풀이") for s in r.steps)


def summary(name: str, found: dict[str, AgentResult]) -> None:
    rows = list(found.values())
    stops = Counter(r.stop for r in rows)
    tools = Counter(s.tool for r in rows for s in r.steps)
    spread = Counter(r.tool_calls for r in rows)
    print(f"[{name}] {len(rows)}문항, 멈춘 까닭: "
          + ", ".join(f"{k} {v}" for k, v in stops.most_common()))
    print("  도구 호출 수별 문항: " + ", ".join(
        f"{k}번 {spread[k]}" for k in sorted(spread)))
    print("  도구별 호출: " + ", ".join(
        f"{k} {v}" for k, v in tools.most_common()))
    print(f"  같은 검색어 되풀이가 나온 문항 "
          f"{sum(repeat_events(r) > 0 for r in rows)}, 조회 없이(도구 "
          f"0번) 답한 문항 {spread.get(0, 0)}")


def show(item_id: str, name: str, r: AgentResult) -> None:
    print(f"[{item_id} · {name}] 멈춘 까닭 {r.stop}, 모델 호출 "
          f"{r.model_calls}, 도구 호출 {r.tool_calls}, 누적 입력 "
          f"{r.input_tokens:,}토큰")
    for s in r.steps:
        seen = ", ".join(s.seen) if s.seen else s.note
        print(f"  {s.call}. {s.tool}({s.arg!r}) → {seen}")
    cited = [r.context[n - 1].chunk.doc_id for n in r.answer.citations()]
    print(f"  답: {r.answer.text()[:160]}")
    print(f"  인용 조문: {', '.join(dict.fromkeys(cited)) or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트 실행 기록")
    parser.add_argument("--id", help="한 문항만 자세히")
    args = parser.parse_args()
    ch = open_ch15()
    with friendly_errors():
        for name in AGENTS:
            if args.id:
                item = next(i for i in ch.setup.items if i.id == args.id)
                show(item.id, name, answer_one(
                    ch, CELL[name], item, rules.SCORED_RUN).agent)
            else:
                summary(name, results(ch, name))
    print_cost(ch.setup.log)


if __name__ == "__main__":
    main()
