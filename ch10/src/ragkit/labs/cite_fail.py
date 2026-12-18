"""실패 사례: 인용 번호는 맞게 달았는데 그 청크에 없는 내용(5장).

uv run python -m ragkit.labs.cite_fail

검사 셋(인용 없는 문장·없는 번호·깨진 JSON)은 번호가 있는지만 본다.
네 안의 답에서 그 셋을 통과한 실패를 두 가지로 보인다.
① 인용한 청크와 겹치는 글자가 20% 미만인 문장(깨진 글). 네 번째 검사가
   이것을 잡아 한 번 다시 받는다. 첫 시도 글·잡은 까닭·다시 받은 답.
② 예/아니요 질문에서 첫 문장 결론이 기대와 반대인데 인용이 달린 문장.
   인용한 청크가 평가 세트의 근거 구간을 덮으면 그 근거를 같이 찍는다.
   글자는 청크와 겹쳐 네 번째 검사도 통과한다. 이것은 6장(충실도)이 잰다.
"""

from ragkit.generate import PROMPTS, overlap_problems, read_reply
from ragkit.labs.answer_runs import NAMES, prepare, print_costs, run_variant
from ragkit.labs.verdict import YES_NO, conclusion


def caught(setup, results) -> None:
    """네 번째 검사(겹침)에 걸려 다시 받은 답."""
    found = []
    for variant, rows in results.items():
        for r in rows:
            if not r.answer.first:
                continue
            hits = setup.hits(r.item)
            sentences, _, problems = read_reply(variant, r.answer.first,
                                                hits)
            if overlap_problems(sentences, hits):
                found.append((variant, r, sentences, problems))
    print(f"[① 네 번째 검사가 잡은 답] {len(found)}개(검사 셋은 통과)")
    for variant, r, sentences, problems in found:
        print(f"  {NAMES[variant]} {r.item.id} {r.item.question}")
        print(f"    첫 시도: {r.answer.first.strip()}")
        print("      읽은 글: " + " / ".join(s.text for s in sentences))
        print(f"      검사: {', '.join(problems)}")
        left = ", ".join(r.answer.problems) or "문제 없음"
        print(f"    다시 받은 답: {r.answer.text()}")
        print(f"      검사: {left}, 판정 {r.label}")


def covered_quotes(item, chunk) -> list[str]:
    """이 청크가 덮는 평가 세트 근거 구간의 인용문."""
    return [e.quote for e in item.evidence
            if e.doc_id == chunk.doc_id and chunk.start <= e.start
            and e.end <= chunk.end]


def opposite(setup, results) -> None:
    print("[② 결론이 기대와 반대인데 인용이 달린 첫 문장]")
    for variant, rows in results.items():
        for r in rows:
            first = r.answer.sentences[:1]
            if not r.item.expect or not first or not first[0].citations:
                continue
            said = conclusion(first[0].text)
            if said is None or said == r.item.expect:
                continue
            marks = "".join(f"[{n}]" for n in first[0].citations)
            print(f"  {NAMES[variant]} {r.item.id} {r.item.question} "
                  f"(기대 {YES_NO[r.item.expect]})")
            print(f"    답 첫 문장: {first[0].text} {marks}")
            for n in first[0].citations:
                chunk = setup.hits(r.item)[n - 1].chunk
                for quote in covered_quotes(r.item, chunk):
                    print(f"    [{n}] {chunk.doc_id} {chunk.start}–"
                          f"{chunk.end} 안 근거: "
                          f"{' '.join(quote.split())}")


def main() -> None:
    setup = prepare()
    results = {v: run_variant(setup, v) for v in PROMPTS}
    caught(setup, results)
    opposite(setup, results)
    print_costs(setup)


if __name__ == "__main__":
    main()
