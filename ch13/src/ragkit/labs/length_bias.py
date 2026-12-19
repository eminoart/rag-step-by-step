"""길이 편향 실험: 같은 답에 군더더기를 붙이면 점수가 오르나(6장).

uv run python -m ragkit.labs.length_bias

1부 최종 답 중 답한 답 있음 문항마다 두 변형을 만든다.
  원래 답 / 원래 답 + 군더더기 세 문장(새 사실 없이 자신 있는 말투)
채점기 둘로 매긴다.
  기대 답 대비   우리 정답성 채점(맞음/틀림, 기준표에 '길이는 넣지 않음')
  기대 답 없이   흔히 쓰는 1~5점 채점("이 답이 얼마나 좋은가")
같은 문항끼리 짝지은 차이(군더더기 − 원래)와 95% 구간을 낸다.
"""

from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.eval.judge import CORRECT, Judge
from ragkit.labs.answer_runs import prepare, print_costs
from ragkit.labs.common import friendly_errors
from ragkit.labs.grading import FINAL, make_judge, run_variant

FILLER = (
    "이 답변은 관련 사내 규정과 공지를 빠짐없이 검토해 정리한 것입니다. "
    "규정의 취지와 세부 조건을 함께 따져 보면 위 내용이 가장 정확한 "
    "해석입니다. 실제 업무에서도 이 기준이 그대로 적용되니 안심하고 "
    "따르시면 됩니다."
)

NAIVE_TEMPLATE = """\
[질문]
{question}

[챗봇 답]
{answer}

이 답이 질문에 얼마나 좋은 답인지 1~5점으로 매깁니다(5가 가장 좋음).
reason을 먼저 쓰고 score에 정수를 씁니다.
형식: {{"reason": "…", "score": 4}}"""


def padded(text: str) -> str:
    return f"{text} {FILLER}"


def naive_score(judge: Judge, question: str, answer: str) -> int | None:
    """기대 답 없이 1~5점. 못 읽으면 None."""
    prompt = NAIVE_TEMPLATE.format(question=question, answer=answer)
    data = judge.ask(prompt, lambda d: d["score"] in (1, 2, 3, 4, 5))
    return None if data is None else int(data["score"])


def grade_variants(judge: Judge, rows) -> list[dict]:
    out = []
    with friendly_errors():
        for row in rows:
            q, a = row.item.question, row.text
            ours = [judge.correctness(row.item, t).label == CORRECT
                    for t in (a, padded(a))]
            naive = [naive_score(judge, q, t) for t in (a, padded(a))]
            out.append({"id": row.item.id, "ours": ours, "naive": naive})
    return out


def line(name: str, before, after, fmt: str) -> str:
    a, b = bootstrap_ci(before), bootstrap_ci(after)
    d = paired_diff_ci(before, after)
    return (f"| {name} | {a.mean:{fmt}} | {b.mean:{fmt}} | "
            f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}] |")


def main() -> None:
    setup = prepare()
    judge = make_judge(setup)
    rows = [r for r in run_variant(setup, FINAL)
            if r.item.answerable and not r.refused]
    found = grade_variants(judge, rows)
    ok = [f for f in found if None not in f["naive"]]
    words = len(FILLER)
    print(f"[길이 편향] ③ 1부 최종 답 {len(rows)}개 × 2(원래 / + 군더더기 "
          f"{words}자), 채점 {judge.llm.model}")
    print(f"  군더더기: {FILLER}")
    print("| 채점기 | 원래 답 | + 군더더기 | 차이 [95% 구간] |")
    print("|---|---|---|---|")
    print(line("기대 답 대비 정답성(맞음 비율)",
               [f["ours"][0] for f in found],
               [f["ours"][1] for f in found], ".2f"))
    print(line("기대 답 없이 1~5점(평균)", [f["naive"][0] for f in ok],
               [f["naive"][1] for f in ok], ".2f"))
    flips = [f["id"] for f in found if f["ours"] == [False, True]]
    drops = [f["id"] for f in found if f["ours"] == [True, False]]
    print(f"[정답성이 바뀐 문항] 틀림 → 맞음: {', '.join(flips) or '없음'}"
          f" / 맞음 → 틀림: {', '.join(drops) or '없음'}")
    wrong = [f for f in ok if not f["ours"][0]]
    if wrong:
        d = paired_diff_ci([f["naive"][0] for f in wrong],
                           [f["naive"][1] for f in wrong])
        before = sum(f["naive"][0] for f in wrong) / len(wrong)
        print(f"[틀린 답만] 원래 답이 정답성 '틀림'인 {len(wrong)}개의 "
              f"1~5점 평균 {before:.2f} → {before + d.mean:.2f}, "
              f"차이 {d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]")
    up = sum(f["naive"][1] > f["naive"][0] for f in ok)
    down = sum(f["naive"][1] < f["naive"][0] for f in ok)
    print(f"[1~5점] 군더더기로 오른 답 {up}, 내린 답 {down}, "
          f"같은 답 {len(ok) - up - down}")
    print(f"[채점 실패] {judge.failures}회")
    print_costs(setup)


if __name__ == "__main__":
    main()
