"""두 채점기의 일치도와 보정 전후(6장, 결정 day5-6·7·14·17).

uv run python -m ragkit.labs.agreement         # 표본 30건
uv run python -m ragkit.labs.agreement --all   # + 1부 최종 60문항

사람 30건 대신 다른 회사 모델(OpenAI GPT)을 두 번째 채점자로 둔다.
여기 나오는 일치도는 사람 기준(정답)이 아니라 다른 회사 모델과의
일치도다. 사람 라벨은 저자 A가 매긴 8건만 작은 확인 표본으로 쓴다.
① Gemini 대 GPT: 확인용 20건, 표본 30건(--all이면 60문항도)
② 사람 확인 표본: 저자 A 8건 대 Gemini, 대 GPT
③ 보정: 보정용 10건에서 Gemini가 기준과 어긋난 문항을 예시로 붙인
   judge-v2. 기준은 사람 라벨이 있으면 사람, 없으면 GPT. 확인용
   20건으로 보정 전후 Gemini 대 GPT 일치도를 잰다
④ 보정 뒤 GPT 대비 κ가 기준을 넘으면 '자동 채점', 아니면 '사람
   확인 필요'. 한쪽이 한 라벨만 매겨 κ가 퇴화한 지표는 '판단 보류'
   (그때 일치율은 다른 쪽이 그 라벨을 준 비율일 뿐이다)
같은 문항으로 고치고 재면 일치도가 부풀어서 보정과 확인을 나눈다.
"""

import argparse
import math
import sys
from dataclasses import dataclass, replace
from datetime import date

from ragkit.config import MissingApiKeyError
from ragkit.eval.agreement import Agreement, compare, confusion
from ragkit.eval.answer_metrics import NOT_APPLICABLE, Grade, faith_label
from ragkit.eval.judge import (
    CORRECT, WRONG, Example, Judge, calibrated,
)
from ragkit.eval.labels import (
    CALIBRATE, VALIDATE, Label, LabelError, load_sample, read_labels,
)
from ragkit.eval.report import save_run
from ragkit.labs.answer_runs import Row, Setup, prepare, print_costs
from ragkit.labs.grading import (
    FINAL, correct_label, grade_all, grade_row, judge_info, make_gpt_judge,
    make_judge, run_variant,
)
from ragkit.labs.label_sheet import SAMPLE_FILE, sheet_path

KAPPA_MIN = 0.6  # GPT 대비 이 값 이상이면 자동 채점(결정 day5-6·14)
RATERS = ("GPT", "Gemini")  # ①·④의 비교 순서(행 = GPT)
# 퇴화한 쪽이 준 한 라벨 → 표본에 없는 답(판단 보류 이유)
MISSING = {"모두 뒷받침": "근거 없는 답", "맞음": "틀린 답",
           "틀림": "맞는 답"}
MAX_EXAMPLES = 3  # 보정 예시는 지표마다 3개까지
NOT_HUMAN = ("사람 기준(정답)이 아니라 다른 회사 모델(GPT)과의 "
             "일치도입니다")
METRICS = (("correct", "정답성"), ("faith", "충실도"))


@dataclass
class Graded:
    """채점기 판정(정답성·충실도 라벨)."""

    correct: dict[str, str]
    faith: dict[str, str]


def judge_labels(grades: list[Grade]) -> Graded:
    return Graded({g.id: correct_label(g) for g in grades},
                  {g.id: faith_label(g) for g in grades})


def pairs_of(ids, left: dict, right: dict) -> tuple[list, list]:
    """두 쪽 모두 값이 있는 문항만. '해당 없음'(거절)은 뺀다."""
    keep = [i for i in ids if left.get(i) and right.get(i)
            and NOT_APPLICABLE not in (left[i], right[i])]
    return [left[i] for i in keep], [right[i] for i in keep]


def agree(ids, left: dict, right: dict) -> Agreement | None:
    a, b = pairs_of(ids, left, right)
    return compare(a, b) if a else None


def fmt(found: Agreement | None) -> str:
    if found is None:
        return "-"
    r, k = found.rate, found.kappa
    rate = f"{found.n}건, 일치율 {r.mean:.2f} [{r.low:.2f}, {r.high:.2f}]"
    if math.isnan(k.mean):
        return rate + ", κ 계산 불가(두 쪽 모두 한 라벨뿐)"
    if math.isnan(k.low):
        return rate + f", κ {k.mean:.2f} [구간 없음]"
    return rate + f", κ {k.mean:.2f} [{k.low:.2f}, {k.high:.2f}]"


def both_metrics(ids, left: Graded, right: Graded) -> dict:
    return {"correct": agree(ids, left.correct, right.correct),
            "faith": agree(ids, left.faith, right.faith)}


def as_graded(labels: dict[str, Label]) -> Graded:
    return Graded({i: lb.correct for i, lb in labels.items()},
                  {i: lb.faith for i, lb in labels.items()})


def apart(ids, left: Graded, right: Graded,
          names: tuple[str, str]) -> list[tuple[str, str]]:
    """두 쪽 판정이 다른 문항: (id, 설명 한 줄) 목록."""
    found = []
    for key, metric in METRICS:
        a, b = getattr(left, key), getattr(right, key)
        for i in ids:
            if a.get(i) and b.get(i) and a[i] != b[i]:
                found.append((i, f"{i} {metric}({names[0]} {a[i]} / "
                                 f"{names[1]} {b[i]})"))
    return found


def joined(found: list[tuple[str, str]]) -> str:
    return "; ".join(text for _, text in found) or "없음"


# ---- 보정: 기준(사람 > GPT)과 Gemini가 어긋난 문항을 예시로

def gpt_reason(grade: Grade) -> str:
    """GPT 판정 이유: 정답성 이유 + 뒷받침 안 된 주장."""
    parts = [grade.reason] if grade.reason else []
    parts += [f"근거 없는 주장: {c.text}"
              for c in grade.claims if not c.supported]
    return " / ".join(parts)


def reference(ids, human: dict[str, Label],
              gpt: dict[str, Grade]) -> dict[str, Label]:
    """보정 기준: 사람 라벨이 있으면 사람, 없으면 GPT 판정."""
    out = {}
    for i in ids:
        g = gpt[i]
        out[i] = Label(correct_label(g), faith_label(g), gpt_reason(g))
        if i in human:
            out[i] = human[i]  # 사람과 GPT가 다르면 사람을 따른다
    return out


def examples(
    ids, rows: dict[str, Row], ref: dict[str, Label], machine: Graded,
) -> tuple[tuple[Example, ...], tuple[Example, ...]]:
    correct, faith = [], []
    for i in ids:
        row, lb = rows[i], ref[i]
        e = Example(row.item.question, row.item.answer, row.text, "", "",
                    id=i)
        if lb.correct and lb.correct != machine.correct[i]:
            correct.append(replace(e, label=lb.correct, reason=lb.reason))
        if lb.faith not in ("", NOT_APPLICABLE, machine.faith[i]):
            faith.append(replace(e, label=lb.faith, reason=lb.reason))
    return tuple(correct[:MAX_EXAMPLES]), tuple(faith[:MAX_EXAMPLES])


def listed(found: tuple[Example, ...]) -> str:
    """예시 문항과 붙인 판정: (c089 틀림, q07 맞음)."""
    if not found:
        return ""
    return "(" + ", ".join(f"{e.id} {e.label}" for e in found) + ")"


def regrade(judge: Judge, setup: Setup, rows: dict[str, Row],
            ids) -> Graded | None:
    """보정한 채점기로 다시 채점. 캐시에 없고 키도 없으면 None."""
    try:
        return judge_labels([grade_row(judge, setup, rows[i])
                             for i in ids])
    except MissingApiKeyError:
        return None


# ---- 출력

def print_confusion(title: str, rows: list, cols: list) -> None:
    labels = (CORRECT, WRONG)
    table = confusion(rows, cols, labels)
    print(f"  {title} (행 = GPT, 열 = Gemini)")
    print(f"  {'':6}" + "".join(f"{lb:>6}" for lb in labels))
    for lb, row in zip(labels, table):
        print(f"  {lb:6}" + "".join(f"{n:>6}" for n in row))


def print_pair(label: str, found: dict) -> None:
    for key, metric in METRICS:
        print(f"  {label} {metric}: {fmt(found[key])}")


def verdict(found: Agreement | None) -> str:
    """κ로 판단한다. κ가 퇴화하면 판단 보류(결정 day5-17)."""
    if found is None:
        return "사람 확인 필요"
    if found.degenerate():
        return f"판단 보류({missing(found)}이 표본에 없음)"
    ok = found.kappa.mean >= KAPPA_MIN
    return "자동 채점" if ok else "사람 확인 필요"


def missing(found: Agreement) -> str:
    """한 라벨만 준 쪽에서 보면 표본에 없는 답."""
    label = next(lb for lb in found.only if lb)
    return MISSING.get(label, f"'{label}' 말고 다른 답")


def basis(found: Agreement | None, names=RATERS) -> str:
    """판단 근거 한 줄: 어느 기준으로 봤고, 퇴화면 왜 보류인지.
    names: 비교한 두 쪽 이름(왼쪽, 오른쪽). 7장 ④는 Astra 대 채점기."""
    if found is None:
        return "견줄 문항 없음"
    k = found.kappa.mean
    if not found.degenerate():
        sign = "≥" if k >= KAPPA_MIN else "<"
        return f"κ {k:.2f} {sign} {KAPPA_MIN}"
    if all(found.only):
        return both_one_label(found, names)
    side = 0 if found.only[0] else 1  # 한 라벨만 준 쪽
    who, other = names[side], names[1 - side]
    label = found.only[side]
    return (f"{who}가 {found.n}건 모두 '{label}' → 한쪽이 한 라벨뿐"
            f"이라 κ는 늘 0(p_e = p_o). 이때 일치율 "
            f"{found.rate.mean:.2f}는 {other}가 '{label}'을 준 비율과"
            " 같아 판단 근거가 못 됨")


def both_one_label(found: Agreement, names=RATERS) -> str:
    """두 쪽 모두 한 라벨: 같으면 κ 계산 불가, 다르면 κ 0."""
    who = ", ".join(f"{name}가 {found.n}건 모두 '{lb}'"
                    for name, lb in zip(names, found.only))
    k = found.kappa.mean
    kappa = "κ 계산 불가" if math.isnan(k) else f"κ {k:.2f}"
    return (f"{who} → 두 쪽 모두 한 라벨뿐이라 {kappa}. 일치율 "
            f"{found.rate.mean:.2f}도 판단 근거가 못 됨")


def ids_where(sample: dict, key: str, value) -> list[str]:
    return [s["id"] for s in sample["items"] if s[key] == value]


def human_labels() -> dict[str, Label]:
    """저자 A가 다 매긴 줄만(결정 14로 30건 중 8건)."""
    try:
        labels = read_labels(sheet_path("A"))
    except LabelError as e:
        sys.exit(str(e))
    return {i: lb for i, lb in labels.items() if lb.done()}


def main() -> None:
    parser = argparse.ArgumentParser(description="두 채점기 일치도")
    parser.add_argument("--all", action="store_true",
                        help="1부 최종 60문항 전체도 GPT로 채점해 견줌")
    args = parser.parse_args()
    sample = load_sample(SAMPLE_FILE)
    human = human_labels()
    setup = prepare()
    final = run_variant(setup, FINAL)
    rows = {r.item.id: r for r in final}
    ids = [s["id"] for s in sample["items"]]
    gemini, gpt = make_judge(setup), make_gpt_judge(setup)
    grades = {name: {g.id: g for g in grade_all(j, setup,
                                                [rows[i] for i in ids])}
              for name, j in (("gemini", gemini), ("gpt", gpt))}
    report(setup, sample, rows, (gemini, gpt), grades, human)
    if args.all:
        report_all(setup, final, gemini, gpt)
    print_costs(setup)


def report(setup, sample, rows, judges, grades, human) -> dict:
    gemini, gpt = judges
    ids = [s["id"] for s in sample["items"]]
    val = ids_where(sample, "split", VALIDATE)
    cal = ids_where(sample, "split", CALIBRATE)
    v1 = judge_labels(list(grades["gemini"].values()))
    ref = judge_labels(list(grades["gpt"].values()))
    g_info, r_info = judge_info(gemini), judge_info(gpt)
    print(f"[기준] 두 번째 채점자 {r_info['judge_model']}(OpenAI) "
          f"{r_info['judge_prompt']}(해시 {r_info['judge_prompt_hash']}): "
          "Gemini 채점기와 같은 기준표·틀·입력")
    print(f"  {NOT_HUMAN}")
    print(f"[① Gemini 대 GPT] {g_info['judge_model']} "
          f"{g_info['judge_prompt']}(해시 {g_info['judge_prompt_hash']}) "
          f"대 {r_info['judge_model']}, 보정 전")
    before = both_metrics(val, ref, v1)
    print_pair(f"확인용 {len(val)}건", before)
    whole = both_metrics(ids, ref, v1)
    print_pair(f"표본 {len(ids)}건", whole)
    print_confusion(f"정답성 혼동표, 확인용 {len(val)}건, 보정 전",
                    *pairs_of(val, ref.correct, v1.correct))
    found = apart(ids, v1, ref, ("Gemini", "GPT"))
    print(f"  두 채점기가 다른 문항 {len(found)}건:")
    for i, text in found:
        print(f"    [{'보정' if i in cal else '확인'}] {text}")
    by_human = print_humans(human, v1, ref)
    v2, after = calibrate(setup, rows, gemini, cal, val, human,
                          grades["gpt"], v1, ref)
    final = after or before
    which = "보정 뒤" if after else "보정 전"
    print(f"[④ 판단] {which} 확인용 {len(val)}건, GPT 대비 κ ≥ "
          f"{KAPPA_MIN}이면 자동 채점(결정 day5-6·14)")
    print("  한쪽이 한 라벨만 매겨 κ가 퇴화한 지표는 판단 보류"
          "(결정 day5-17)")
    for key, metric in METRICS:
        print(f"  {metric}: {verdict(final[key])}")
        print(f"    근거: {basis(final[key])}")
    print(f"  ({NOT_HUMAN}. 사람 확인 표본은 ②)")
    result = {"kappa_min": KAPPA_MIN, "reference": r_info,
              "reference_is_human": False, "before": g_info,
              "gemini_gpt_before": _dump(before),
              "gemini_gpt_sample": _dump(whole),
              "human_check": by_human,
              "after": judge_info(v2) if after else None,
              "gemini_gpt_after": _dump(after) if after else None,
              "status": {k: verdict(v) for k, v in final.items()},
              "basis": {k: basis(v) for k, v in final.items()}}
    record = {"name": "ch06-agreement",
              "date": date.today().isoformat(),
              "evalset": {"name": setup.meta["name"]}, "result": result}
    print(f"[저장] {save_run(record)}")
    return result


def print_humans(human: dict[str, Label], v1: Graded, ref: Graded):
    """② 사람 확인 표본: 저자 A가 매긴 문항만."""
    ids = list(human)
    people = as_graded(human)
    print(f"[② 사람 확인 표본] 저자 A가 매긴 {len(ids)}건: "
          f"{', '.join(ids)}")
    print(f"  {len(ids)}건뿐이라 구간이 넓습니다. 한쪽이 거의 한 "
          "라벨이면 일치율이 높아도 κ는 낮거나 계산되지 않습니다")
    out = {}
    for name, machine in (("Gemini", v1), ("GPT", ref)):
        found = both_metrics(ids, people, machine)
        print_pair(f"사람 대 {name}", found)
        out[name.lower()] = _dump(found)
    for name, machine in (("Gemini", v1), ("GPT", ref)):
        found = apart(ids, people, machine, ("사람", name))
        print(f"  사람과 {name}가 다른 문항: {joined(found)}")
    return out


def calibrate(setup, rows, gemini, cal, val, human, gpt_grades, v1, ref):
    """③ 보정: judge-v2를 만들고 확인용으로 보정 뒤를 잰다."""
    known = [i for i in cal if i in human]
    print(f"[③ 보정] 보정용 {len(cal)}건. 기준은 사람 라벨이 있으면 사람"
          f"({', '.join(known) or '없음'}), 없으면 GPT")
    clash = apart(known, as_graded(human), ref, ("사람", "GPT"))
    print(f"  사람과 GPT가 다른 보정용 문항(사람을 따름): {joined(clash)}")
    ref_labels = reference(cal, human, gpt_grades)
    ex_c, ex_f = examples(cal, rows, ref_labels, v1)
    v2 = calibrated(gemini, ex_c, ex_f)
    print(f"  Gemini가 기준과 어긋난 문항을 예시로: 정답성 {len(ex_c)}개"
          f"{listed(ex_c)}, 충실도 {len(ex_f)}개{listed(ex_f)} → "
          f"{v2.version}(해시 {v2.prompt_hash()})")
    if not ex_c and not ex_f:
        print("  보정용에서 어긋난 문항이 없어 judge-v1을 그대로 쓴다")
        return v2, None
    found = regrade(v2, setup, rows, val)
    if found is None:
        print("  보정 뒤 채점이 캐시에 없고 Gemini 키가 없어 건너뜀(키를 "
              "넣고 다시 실행)")
        return v2, None
    after = both_metrics(val, ref, found)
    print_pair(f"보정 뒤 확인용 {len(val)}건", after)
    print_confusion(f"정답성 혼동표, 확인용 {len(val)}건, 보정 뒤",
                    *pairs_of(val, ref.correct, found.correct))
    moved = apart(val, v1, found, ("v1", "v2"))
    print(f"  보정으로 판정이 바뀐 확인용 문항: {joined(moved)}")
    return v2, after


def report_all(setup, final: list[Row], gemini, gpt) -> None:
    """--all: 1부 최종 60문항 전체(표본 밖 30건 포함)."""
    v1 = judge_labels(grade_all(gemini, setup, final))
    ref = judge_labels(grade_all(gpt, setup, final))
    ids = [r.item.id for r in final]
    print(f"[①-전체] 1부 최종 {len(ids)}문항, Gemini judge-v1 대 GPT "
          "(보정 전, 참고)")
    print_pair(f"{len(ids)}문항", both_metrics(ids, ref, v1))
    found = apart(ids, v1, ref, ("Gemini", "GPT"))
    print(f"  두 채점기가 다른 문항 {len(found)}건: {joined(found)}")


def _dump(found: dict) -> dict:
    out = {}
    for k, v in found.items():
        if v is None:
            out[k] = None
            continue
        out[k] = {"n": v.n, "only": list(v.only),
                  "rate": [v.rate.mean, v.rate.low, v.rate.high],
                  "kappa": [_num(x) for x in (v.kappa.mean, v.kappa.low,
                                              v.kappa.high)]}
    return out


def _num(x: float) -> float | None:
    return None if math.isnan(x) else x  # JSON에 NaN을 쓰지 않는다


if __name__ == "__main__":
    main()
