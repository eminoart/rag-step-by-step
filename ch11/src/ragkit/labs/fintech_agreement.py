"""핀테크 문서에서 충실도를 다시 잰다: 두 채점기 일치도(7장, 결정 day6-6·7).

uv run python -m ragkit.labs.fintech_agreement

6장에서 충실도는 '판단 보류'였다(Gemini가 30건 모두 '모두 뒷받침'이라
κ가 퇴화). 그래서 근거 없는 값이 든 답을 일부러 섞는다.
① 실제 답 20 + 바꾼 답 10을 Gemini judge-v2와 GPT로 채점
② 바꾼 답 10건을 각 채점기가 몇 건 잡았나(충실도가 '모두 뒷받침' 아님)
③ GPT 대비 κ ≥ 0.6이면 자동 채점, 퇴화하면 판단 보류(6장 규칙 그대로)
④ 세 번째 모델: 시트 A 표본 10건을 사람 대신 gpt-6.2-astra가 매긴
   라벨(결정 day6-11, labs.fintech_astra_labels). 없으면 '라벨 대기'
여기 일치도는 모두 사람 기준이 아니라 모델끼리의 일치도다.
"""

import sys
from datetime import date

from ragkit.eval.answer_metrics import ALL, faith_label
from ragkit.eval.labels import LabelError, load_sample, read_labels
from ragkit.eval.report import save_run
from ragkit.config import ASTRA_MODEL, GPT_JUDGE_MODEL
from ragkit.labs.agreement import (
    KAPPA_MIN, METRICS, NOT_HUMAN, Graded, _dump, agree, apart,
    as_graded, basis, fmt, joined, verdict,
)
from ragkit.labs.fintech import (
    LATEST, answer_run, costs, gpt_judge, grade_row, judge, open_fintech,
    print_cost, search_run,
)
from ragkit.labs.fintech_astra_labels import ASTRA_SHEET
from ragkit.labs.fintech_label_sheet import SAMPLE_FILE
from ragkit.labs.grading import correct_label

WAITING = "라벨 대기"
THIRD = ("사람 라벨이 아니라 세 번째 모델(OpenAI Astra)의 라벨입니다. "
         "사람은 매기지 않았습니다")


def labels_of(grades: dict) -> Graded:
    return Graded({i: correct_label(g) for i, g in grades.items()},
                  {i: faith_label(g) for i, g in grades.items()})


def grade_all(jg, run, rows: dict, sample: dict) -> dict:
    """실제 답(id)과 바꾼 답(id+'x')을 한 채점기로."""
    out = {}
    for s in sample["items"]:
        out[s["id"]] = grade_row(jg, run, rows[s["id"]])
    for a in sample["altered"]:
        out[a["id"] + "x"] = grade_row(jg, run, rows[a["id"]],
                                       text=a["text"])
    return out


def both(ids, left: Graded, right: Graded) -> dict:
    return {key: agree(ids, getattr(left, key), getattr(right, key))
            for key, _ in METRICS}


def astra_labels() -> dict:
    try:
        labels = read_labels(ASTRA_SHEET)
    except FileNotFoundError:
        return {}
    except LabelError as e:
        sys.exit(str(e))
    return {i: lb for i, lb in labels.items() if lb.done()}


def main() -> None:
    try:
        sample = load_sample(SAMPLE_FILE)
    except FileNotFoundError:
        sys.exit(f"표본 파일이 없습니다: {SAMPLE_FILE}\n  "
                 "labs.fintech_label_sheet를 먼저 실행하세요.")
    items, meta = open_fintech()
    log = costs()
    run = search_run(LATEST, items, log)
    rows = {r.item.id: r for r in answer_run(run)}
    gemini, gpt = judge(log), gpt_judge(log)
    grades = {"gemini": grade_all(gemini, run, rows, sample),
              "gpt": grade_all(gpt, run, rows, sample)}
    g, r = labels_of(grades["gemini"]), labels_of(grades["gpt"])
    real = [s["id"] for s in sample["items"]]
    fake = [a["id"] + "x" for a in sample["altered"]]
    print(f"[① 표본] {LATEST.name}의 실제 답 {len(real)} + 값을 바꾼 답 "
          f"{len(fake)}, 채점 Gemini {gemini.version}(해시 "
          f"{gemini.prompt_hash()}) 대 GPT {gpt.version}")
    print(f"  {NOT_HUMAN}")
    whole = both(real + fake, r, g)
    for key, metric in METRICS:
        print(f"  {len(real) + len(fake)}건 {metric}: {fmt(whole[key])}")
    only_real = both(real, r, g)
    for key, metric in METRICS:  # 바꾼 답을 빼면(참고)
        print(f"  실제 답 {len(real)}건만 {metric}: {fmt(only_real[key])}")
    print(f"    충실도 근거(실제 답만): {basis(only_real['faith'])}")
    caught = print_caught(sample, g, r)
    print(f"[③ 판단] GPT 대비 κ ≥ {KAPPA_MIN}이면 자동 채점, κ가 "
          "퇴화하면 판단 보류(6장과 같은 규칙)")
    status = {}
    for key, metric in METRICS:
        status[key] = verdict(whole[key])
        print(f"  {metric}: {status[key]}")
        print(f"    근거: {basis(whole[key])}")
    third = print_third(real, g, r)
    record = {"name": "ch07-agreement", "date": date.today().isoformat(),
              "evalset": {"name": meta["name"]},
              "result": {"kappa_min": KAPPA_MIN,
                         "gemini_gpt": _dump(whole),
                         "gemini_gpt_real": _dump(only_real),
                         "caught": caught, "status": status,
                         "basis": {k: basis(v) for k, v in whole.items()},
                         "third": third}}
    print(f"[저장] {save_run(record)}")
    print_cost(log)


def print_caught(sample: dict, g: Graded, r: Graded) -> dict:
    """② 바꾼 답에서 '모두 뒷받침'이 아니라고 본 건수."""
    fake = [a["id"] + "x" for a in sample["altered"]]
    caught = {name: [i for i in fake if labels.faith[i] != ALL]
              for name, labels in (("gemini", g), ("gpt", r))}
    print(f"[② 바꾼 답 {len(fake)}건] 인용 청크에 없는 값을 넣은 답")
    for name, found in caught.items():
        missed = [i[:-1] for i in fake if i not in found]
        print(f"  {name}: {len(found)}/{len(fake)}건 잡음, 놓친 답 "
              f"{', '.join(missed) or '없음'}")
    return {k: len(v) for k, v in caught.items()} | {"of": len(fake)}


def print_third(real: list[str], g: Graded, r: Graded) -> dict:
    """④ 시트 A 표본 10건: Astra 라벨 대 두 채점기(결정 day6-11)."""
    third = astra_labels()
    if not third:
        print(f"[④ 세 번째 모델] {WAITING}: {ASTRA_SHEET}가 없습니다. "
              "labs.fintech_astra_labels를 먼저 실행합니다")
        return {"status": WAITING, "n": 0}
    ids = [i for i in real if i in third]
    astra = as_graded(third)
    print(f"[④ 세 번째 모델] {ASTRA_MODEL}가 매긴 {len(ids)}건"
          "(시트 A 표본 그대로)")
    print(f"  {THIRD}")
    print(f"  견주는 쪽: Gemini judge-v2, GPT {GPT_JUDGE_MODEL}(①과 같음)")
    print(f"  {len(ids)}건뿐이라 ③ 판단에는 쓰지 않고 참고로만 본다"
          "(충실도는 거절 '해당 없음'을 뺀 건수)")
    out = {"status": "매김", "n": len(ids), "rater": ASTRA_MODEL}
    for key, name, machine in (("gemini", "Gemini", g), ("gpt", "GPT", r)):
        found = both(ids, astra, machine)
        for k, metric in METRICS:
            print(f"  Astra 대 {name} {metric}: {fmt(found[k])}")
            print(f"    근거: {basis(found[k], ('Astra', name))}")
        print(f"    갈린 문항: "
              f"{joined(apart(ids, astra, machine, ('Astra', name)))}")
        out[key] = _dump(found)
    return out


if __name__ == "__main__":
    main()
