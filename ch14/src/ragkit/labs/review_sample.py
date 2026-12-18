"""독자 실습: 평가 세트 초안에서 10문항을 뽑아 직접 검토해 본다(4장).

uv run python -m ragkit.labs.review_sample
uv run python -m ragkit.labs.review_sample --seed 1   # 다른 10문항

검토 기준 5줄과 문항(질문·기대 답·근거)을 찍는다. 문항마다
유지·고침·버림을 정해 보고, 책의 작가 검토 결과(policy-v1)와 견준다.
"""

import argparse
import random

from ragkit.eval.review_sheet import CRITERIA
from ragkit.labs.evaluate import open_evalset
from ragkit.labs.rag import POLICY_DIR
from ragkit.pipeline import read_docs

SAMPLE = 10


def main() -> None:
    parser = argparse.ArgumentParser(description="표본 10문항 검토")
    parser.add_argument("--evalset", default="policy-v1-draft")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items, _ = open_evalset(args.evalset)
    synth = [i for i in items if i.tags["source"] == "synth"]
    picked = random.Random(args.seed).sample(synth, SAMPLE)
    docs = {d.id: d for d in read_docs(POLICY_DIR)}
    print("[검토 기준]")
    for n, line in enumerate(CRITERIA, 1):
        print(f"  {n}. {line}")
    for item in sorted(picked, key=lambda i: i.id):
        t = item.tags
        print(f"\n[{item.id}] {t['type']} · {t['style']} · "
              f"{'답 있음' if item.answerable else '답 없음'}")
        print(f"  질문: {item.question}")
        print(f"  기대 답: {item.answer}")
        for e in item.evidence:
            quote = " ".join(e.quote.split())
            print(f"  근거: {docs[e.doc_id].title}({e.doc_id}) “{quote}”")
        print("  판정: 유지 / 고침 / 버림 → ")


if __name__ == "__main__":
    main()
