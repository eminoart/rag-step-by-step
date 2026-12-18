"""학습 쌍 만들기와 누수 검사(부록 ① 1단계).

uv run python -m ragkit.labs.make_pairs

2부 기본 청크 124개마다 gemini-3.8-flash로 질문 3개를 만든다.
저장소의 cache/ch11-pairs.jsonl에서 재생하므로 키가 없어도 된다.
학습 질문은 Gemini로 임베딩해 평가 76문항과 견주고(누수 검사),
걸린 쌍은 학습에서 뺀다.
"""

import argparse
from collections import Counter

from ragkit.finetune.leak import COSINE_CUT, N, NGRAM_CUT
from ragkit.finetune.pairs import PER_CHUNK
from ragkit.labs.fintech import costs, print_cost
from ragkit.labs.keyword import prepare
from ragkit.labs.model_runs import pair_set
from ragkit.labs.transform_runs import PRICE_DAY, tally


def main() -> None:
    p = argparse.ArgumentParser(description="부록 ① 학습 쌍")
    p.add_argument("--doc", default="pds-02", help="예로 볼 문서 id")
    args = p.parse_args()
    log = costs()
    setup = prepare(log)
    ps = pair_set(setup, log)
    chunks = setup.dense.chunks
    per = Counter(p.chunk for p in ps.pairs)
    short = len(chunks) - sum(1 for n in per if per[n] == PER_CHUNK)
    print(f"[학습 쌍] 청크 {len(chunks)}개 × 질문 {PER_CHUNK}개 → "
          f"{len(ps.pairs)}쌍(질문이 {PER_CHUNK}개가 아닌 청크 {short}개)")
    show_example(ps, chunks, args.doc)
    show_leaks(ps, setup)
    show_cost(ps)
    print_cost(log)


def show_example(ps, chunks, doc_id: str) -> None:
    first = next((p for p in ps.pairs if p.doc_id == doc_id), None)
    if first is None:
        raise SystemExit(f"문서 {doc_id}의 학습 쌍이 없습니다. "
                         "--doc pds-02처럼 청크가 있는 문서를 주세요.")
    head = chunks[first.chunk].text.splitlines()[0]
    print(f"  예) 정답 조각 {doc_id} '{head}'에서 만든 질문")
    for p in ps.pairs:
        if p.chunk == first.chunk:
            print(f"    {p.id}  {p.question}")


def show_leaks(ps, setup) -> None:
    print(f"[누수 검사] 평가 {len(setup.items)}문항과 견줌: 글자 {N}-gram "
          f"자카드 ≥ {NGRAM_CUT} 또는 임베딩 코사인 ≥ {COSINE_CUT:.2f}")
    print(f"  걸린 쌍 {len(ps.leaks)}개 → 학습에 쓰는 쌍 "
          f"{len(ps.kept)}개")
    questions = {p.id: p.question for p in ps.pairs}
    asked = {i.id: i.question for i in setup.items}
    for leak in ps.leaks[:5]:
        print(f"  {leak.pair_id} ↔ {leak.eval_id}  글자 {leak.ngram:.2f}"
              f" · 코사인 {leak.cosine:.2f}({leak.reason})")
        print(f"    학습: {questions[leak.pair_id]}")
        print(f"    평가: {asked[leak.eval_id]}")


def show_cost(ps) -> None:
    print(f"[예상 비용] 캐시 없이 처음 돌릴 때(실행일 단가 / {PRICE_DAY} "
          "단가). 캐시 재생이면 $0")
    print("| 무엇 | 호출 | 입력·출력 토큰 | 실행일 | 2027-01-01부터 |")
    print("|---|---|---|---|---|")
    for name, log in (("질문 만들기(청크마다)", ps.gen),
                      ("학습 질문 임베딩", ps.embed)):
        now, later = tally(log), tally(log, PRICE_DAY)
        print(f"| {name} | {now['calls']} | {now['input']:,} · "
              f"{now['output']:,} | ${now['usd']:.4f} | "
              f"${later['usd']:.4f} |")


if __name__ == "__main__":
    main()
