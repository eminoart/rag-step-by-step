"""'결론 먼저' 규칙(④)이 q04·q06을 고쳤나, 다른 문항은 깨졌나(5장).

uv run python -m ragkit.labs.conclusion

4장 answer_check에서 검색은 맞았는데 답이 틀린 두 문항(q04·q06)은
예/아니요 질문인데 첫 문장 결론이 없거나 반대였다. ③(구조화 출력)에
'첫 문장에 결론' 규칙만 더한 ④로 두 문항을 보고, 답 있음 50문항
전체에서 사실표 판정이 바뀐 문항을 모두 찍는다(결정 day5-2).
"""

from ragkit.labs.answer_runs import (
    NAMES, count, paired, prepare, print_costs, run_v0, run_variant,
)
from ragkit.labs.verdict import YES_NO, conclusion, first_sentence

TARGETS = ("q04", "q06")
BEFORE, AFTER = "json", "json-first"


def short(text: str, width: int = 60) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= width else flat[:width] + "…"


def print_targets(results: dict) -> None:
    for item_id in TARGETS:
        row = next(r for r in results["v0"] if r.item.id == item_id)
        expect = YES_NO[row.item.expect]
        print(f"[{item_id}] {row.item.question} (기대 결론: {expect})")
        for name, rows in results.items():
            r = next(r for r in rows if r.item.id == item_id)
            said = conclusion(first_sentence(r.text))
            said = YES_NO.get(said, "없음")
            print(f"  {NAMES[name]:<12} {r.label:<6} 첫 문장 결론 "
                  f"{said:<3} | {short(r.text)}")


def print_changes(results: dict, base: str, new: str) -> None:
    """답 있음 문항 중 사실표 판정이 바뀐 것."""
    old = {r.item.id: r for r in results[base]}
    changed = [(old[r.item.id], r) for r in results[new]
               if r.item.answerable and old[r.item.id].label != r.label]
    print(f"[판정이 바뀐 문항] {NAMES[base]} → {NAMES[new]}: "
          f"{len(changed)}개")
    for a, b in changed:
        print(f"  {b.item.id} {a.label} → {b.label}  "
              f"{short(b.item.question, 34)} | {short(b.text, 40)}")
    d = paired(results[base], results[new], "fact_ok")
    print(f"  사실표 맞음 {count(results[base], 'fact_ok')} → "
          f"{count(results[new], 'fact_ok')}, 짝지은 차이 "
          f"{d.mean:+.3f} [{d.low:+.3f}, {d.high:+.3f}]")


def main() -> None:
    setup = prepare()
    results = {"v0": run_v0(setup),
               BEFORE: run_variant(setup, BEFORE),
               AFTER: run_variant(setup, AFTER)}
    print_targets(results)
    print_changes(results, BEFORE, AFTER)
    print_changes(results, "v0", AFTER)
    print_costs(setup)


if __name__ == "__main__":
    main()
