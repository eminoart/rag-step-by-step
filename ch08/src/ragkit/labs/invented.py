"""장 첫 장면 재현: v0가 답 없는 질문에 무엇을 했나(5장).

uv run python -m ragkit.labs.invented

평가 세트의 답 없음 10문항에 v0(2장 프롬프트)로 답을 받아, 거절했는지
(2장 거절 표현 목록)와 거절하지 않았다면 덧붙인 문장이 문서에 있는지
본다. 문장마다 두 글자 묶음이 가장 많이 겹치는 문서와 그 비율,
문서 어디에도 없는 숫자를 찍는다. '규정에 없는 예외 조항'을 지어냈는지
가리는 것은 사람이다(판단 근거만 찍는다).
"""

from ragkit.facts import numbers_with_unit
from ragkit.generate import SENTENCE_END, overlap
from ragkit.labs.answer_runs import prepare, print_costs, run_v0


def best_doc(sentence: str, docs) -> tuple[str, float]:
    scores = [(overlap(sentence, [d.text]), d.id) for d in docs]
    share, doc_id = max(scores)
    return doc_id, share


def main() -> None:
    setup = prepare()
    rows = [r for r in run_v0(setup) if not r.item.answerable]
    docs = list(setup.docs.values())
    corpus = set().union(*(numbers_with_unit(d.text) for d in docs))
    answered = [r for r in rows if not r.refused]
    print(f"[v0 답 없음 {len(rows)}문항] 거절 {len(rows) - len(answered)}, "
          f"답함 {len(answered)}")
    for r in rows:
        mark = "거절" if r.refused else "답함"
        print(f"  {r.item.id} {mark} 1위 {setup.top1(r.item):.3f} "
              f"{r.item.question}")
    for r in answered:
        print(f"[답함] {r.item.id} {r.item.question}")
        for sentence in SENTENCE_END.split(" ".join(r.text.split())):
            doc_id, share = best_doc(sentence, docs)
            print(f"  · {sentence}")
            print(f"      가장 많이 겹치는 문서 {doc_id} {share:.2f}")
        extra = sorted(numbers_with_unit(r.text) - corpus)
        print(f"  문서 어디에도 없는 숫자: {', '.join(extra) or '없음'}")
    print_costs(setup)


if __name__ == "__main__":
    main()
