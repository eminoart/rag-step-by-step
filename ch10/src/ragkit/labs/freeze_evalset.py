"""사람 검토 결과를 반영해 평가 세트를 동결한다(4장 절차 ⑤·⑥).

uv run python -m ragkit.labs.freeze_evalset --reviewer 작가

evalsets/review/policy-v1-review.csv의 판정 칸(유지·고침·버림)을 읽어
policy-v1-draft에 반영하고 evalsets/policy-v1.jsonl·.meta.json을 쓴다.
버린 문항 수만큼 같은 유형의 예비 문항(판정 유지·고침)으로 채운다.
이미 동결한 이름은 덮어쓰지 않는다. 고치려면 --version policy-v1.1.
"""

import argparse
import sys
from datetime import date
from pathlib import Path

from ragkit.eval.evalset import (
    EVALSET_DIR, counts, load_evalset, read_items, write_evalset,
)
from ragkit.eval.review_sheet import ReviewError, apply_review, read_review
from ragkit.facts import load_facts
from ragkit.labs.make_evalset import NAME, REVIEW_DIR
from ragkit.labs.rag import POLICY_DIR
from ragkit.pipeline import read_docs


def main() -> None:
    parser = argparse.ArgumentParser(description="검토 반영과 동결")
    parser.add_argument("--sheet", type=Path,
                        default=REVIEW_DIR / f"{NAME}-review.csv")
    parser.add_argument("--reviewer", required=True, help="검토한 사람")
    parser.add_argument("--version", default=NAME, help="동결할 이름")
    args = parser.parse_args()

    if not args.sheet.exists():
        sys.exit(f"검토 시트를 찾지 못했습니다: {args.sheet}\n"
                 "  labs.make_evalset이 만든 CSV에 판정을 적어 두세요.")
    if (EVALSET_DIR / f"{args.version}.jsonl").exists():
        sys.exit(f"{args.version}은 이미 동결했습니다. 고치려면 새 이름"
                 f"(예: --version {args.version}.1)으로 동결하세요.")
    draft, meta = load_evalset(f"{NAME}-draft")
    reserve = read_items(REVIEW_DIR / f"{NAME}-reserve.jsonl")
    pool = {item.id: item for item in draft + reserve}
    docs = {d.id: d for d in read_docs(POLICY_DIR)}
    try:
        items, tally = apply_review(read_review(args.sheet), pool, docs,
                                    load_facts())
    except ReviewError as e:
        sys.exit(f"검토 시트를 반영하지 못했습니다: {e}")

    print("[검토] " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    c = counts(items)
    kinds = ", ".join(f"{k} {v}" for k, v in c["by_type"].items())
    print(f"[동결] {c['items']}문항({kinds}), 답 있음 {c['answerable']}, "
          f"실제 말투 {c['real_style']}")
    meta = meta | {"status": "frozen", "reviewer": args.reviewer,
                   "reviewed": date.today().isoformat(),
                   "review": dict(sorted(tally.items())),
                   "from": f"{NAME}-draft"}
    meta.pop("name", None)
    print(f"[저장] {write_evalset(args.version, items, meta)}")


if __name__ == "__main__":
    main()
