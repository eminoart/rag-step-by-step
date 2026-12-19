"""2홉 확장의 실패 장면과 고침, 15장으로 넘길 문항(14장 2단계).

uv run python -m ragkit.labs.graph_fail

① 실패 장면: 2홉 칸에서 정답성이 기준선 '맞음' → '틀림'이 된 문항을
   모두 찍고, 하나를 골라 자세히 본다. 고르는 차례(코드로 고정):
   기준선 컨텍스트에 있던 근거 조문이 2홉에서 밀려난 문항 → 2홉
   청크가 많은 문항 → id 차례
② 같은 문항을 1홉·고침 칸으로도 본다(고침: 참조·위임만, 다시 골라 2개)
③ 충실도: 2홉·고침이 문항별로 기준선보다 낮은·높은 수, 그리고 낮아진
   문항 중 답이 넓힌 조문(근거 아님)의 청크를 인용한 수
④ 그래프 칸 넷 모두에서 정답성이 0인 다중 홉 문항 = 15장으로 넘김
"""

from ragkit.eval.evalset import EvalItem
from ragkit.labs import graph_rules as rules
from ragkit.labs.fintech import cited, print_cost
from ragkit.labs.graph_runs import CellRun, run_all, values
from ragkit.labs.lawdocs import LawSetup, evidence_ids, prepare

ONE_HOP = "그래프 1홉"
TWO_HOP = "그래프 2홉"
FIXED = "그래프 2홉 + 고침"
MULTI = "다중 홉"
SHOW = 8  # 넓힌 조문을 몇 개까지 찍나


def by_name(runs: list[CellRun]) -> dict[str, CellRun]:
    return {r.cell.name: r for r in runs}


def articles(run: CellRun, item_id: str) -> list[str]:
    return list(dict.fromkeys(h.chunk.doc_id
                              for h in run.contexts[item_id]))


def lost(base: CellRun, run: CellRun, item: EvalItem) -> list[str]:
    """기준선 컨텍스트에는 있었는데 이 칸에서 빠진 근거 조문."""
    had, got = articles(base, item.id), articles(run, item.id)
    return [a for a in evidence_ids(item) if a in had and a not in got]


def drops(base: CellRun, run: CellRun) -> list[str]:
    a, b = values(base, "correct"), values(run, "correct")
    return [i for i in b if a.get(i) == 1 and b[i] == 0]


def pick(base: CellRun, two: CellRun, ids: list[str]) -> str | None:
    items = {i.id: i for i in two.items}
    order = sorted(ids, key=lambda i: (not lost(base, two, items[i]),
                                       -len(two.contexts[i]), i))
    return order[0] if order else None


def rank_in(run: CellRun, item_id: str, article: str) -> int | None:
    for n, hit in enumerate(run.contexts[item_id], 1):
        if hit.chunk.doc_id == article:
            return n
    return None


def show_cell(run: CellRun, item: EvalItem) -> None:
    got = articles(run, item.id)
    found = all(a in got for a in evidence_ids(item))
    grade = run.grades[item.id]
    faith = values(run, "faithful").get(item.id)
    faith = "-" if faith is None else f"{faith:.2f}"
    print(f"  [{run.cell.name}] 청크 {len(run.contexts[item.id])}개 · "
          f"조문 {len(got)}개, 근거 전부 {'있음' if found else '없음'}, "
          f"정답성 {grade.verdict or '거절'}, 충실도 {faith}")
    grown = run.grown.get(item.id) or []
    if grown:
        more = " …" if len(grown) > SHOW else ""
        print(f"    넓힌 조문 {len(grown)}: "
              + ", ".join(grown[:SHOW]) + more)


def scene(runs: dict[str, CellRun], setup: LawSetup) -> None:
    base, two = runs[rules.BASELINE], runs[TWO_HOP]
    ids = drops(base, two)
    items = {i.id: i for i in two.items}
    pushed = [i for i in ids if lost(base, two, items[i])]
    print(f"[실패 장면] 2홉에서 정답성이 기준선 맞음 → 틀림인 문항 "
          f"{len(ids)}: " + ", ".join(ids))
    print(f"  그중 기준선에 있던 근거 조문이 2홉에서 밀려난 문항 "
          f"{len(pushed)}: " + (", ".join(pushed) or "없음"))
    item_id = pick(base, two, ids)
    if item_id is None:
        return
    item = items[item_id]
    print(f"[{item.id}] ({item.tags['type']}) {item.question}")
    print(f"  근거 조문: {', '.join(evidence_ids(item))}")
    for name in (rules.BASELINE, ONE_HOP, TWO_HOP, FIXED):
        show_cell(runs[name], item)
    for a in lost(base, two, item):
        print(f"  밀려난 근거 {a}: 기준선 {rank_in(base, item.id, a)}위 → "
              f"그래프 칸 시작 {rules.START_K}개 밖, "
              f"간선 {setup.graph.degree(a)}개라 넓히기로 못 돌아옴")
    print(f"  기준선 답: {base.row(item.id).text[:160]}")
    print(f"  2홉 답: {two.row(item.id).text[:160]}")
    print(f"  2홉 채점 이유: {two.grades[item.id].reason[:140]}")


def cites_grown(run: CellRun, item: EvalItem) -> bool:
    """답이 넓힌 조문(시드 청크에 없고 근거도 아닌)의 청크를 인용했나."""
    start = {h.chunk.doc_id for h in run.contexts[item.id][:rules.START_K]}
    evidence = set(evidence_ids(item))
    for _, hit in cited(run, run.row(item.id)):
        if hit.chunk.doc_id not in start | evidence:
            return True
    return False


def faith_report(runs: dict[str, CellRun]) -> None:
    print("[충실도] 문항별로 기준선과 견줌(둘 다 답한 문항)")
    base = values(runs[rules.BASELINE], "faithful")
    for name in (ONE_HOP, TWO_HOP, FIXED):
        run = runs[name]
        mine = values(run, "faithful")
        both = [i for i in mine if i in base]
        down = [i for i in both if mine[i] < base[i]]
        up = sum(mine[i] > base[i] for i in both)
        items = {i.id: i for i in run.items}
        grown = [i for i in down if cites_grown(run, items[i])]
        print(f"  {name}: 낮음 {len(down)} · 높음 {up}(/{len(both)}). "
              f"낮아진 문항 중 넓힌 조문(근거 아님)을 인용한 것 "
              f"{len(grown)}" + (": " + ", ".join(grown) if grown else ""))


def handover(runs: dict[str, CellRun]) -> None:
    graph_cells = [runs[n] for n in rules.CANDIDATES]
    multi = [i.id for i in graph_cells[0].items
             if i.tags["type"] == MULTI]
    left = [i for i in multi
            if all(values(r, "correct").get(i) == 0 for r in graph_cells)]
    base = values(runs[rules.BASELINE], "correct")
    solved = [i for i in left if base.get(i) == 1]
    print(f"[15장으로] 그래프 칸 {len(graph_cells)}개 모두 정답성 0인 다중 "
          f"홉 {len(left)}/{len(multi)}: " + ", ".join(left))
    print(f"  그중 기준선은 맞힌 문항 {len(solved)}"
          + (": " + ", ".join(solved) if solved else ""))


def main() -> None:
    setup = prepare()
    runs = by_name(run_all(setup))
    scene(runs, setup)
    faith_report(runs)
    handover(runs)
    print_cost(setup.log)


if __name__ == "__main__":
    main()
