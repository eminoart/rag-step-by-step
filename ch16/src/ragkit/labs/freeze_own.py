"""내 문서 초안에 검토를 반영해 동결한다(16장 끝, 4장 ⑤·⑥과 같은 규칙).

uv run python -m ragkit.labs.freeze_own --name my-docs --reviewer 나

4장 장 끝 과제가 만든 evalsets/own/<이름>-draft.jsonl과
evalsets/own/review/<이름>-review.csv(판정: 유지·고침·버림)를 읽어
evalsets/own/<이름>.jsonl·.meta.json을 쓴다(.gitignore 대상).
- 예비 문항이 없으니 버린 만큼 문항 수가 줄어든다.
- 문서가 초안을 만들 때와 다르면 멈춘다(근거 위치가 어긋나서).
- 이미 동결한 이름은 덮어쓰지 않는다. 고치려면 --version <이름>.1.
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

from ragkit.eval.evalset import (
    DocsChangedError, FrozenChangedError, check_docs, counts,
    load_evalset, write_evalset,
)
from ragkit.eval.own_docs import DocsError, read_folder
from ragkit.eval.review_sheet import ReviewError, apply_review, read_review
from ragkit.labs.make_evalset import OWN_DIR, OWN_REVIEW_DIR, check_name

FEW = 10  # 답 있는 문항이 이보다 적으면 구간이 넓다고 알린다


def check_version(version: str) -> str:
    """동결 이름: 이름 규칙에 '.'까지(예: my-docs.1)."""
    if not re.fullmatch(r"[\w-]+(\.[\w-]+)*", version):
        sys.exit(f"동결 이름에는 글자·숫자·-·_·.만 씁니다: {version!r}")
    return version


def open_draft(name: str):
    """초안과 머리 정보, 초안을 만든 문서. 문제가 있으면 멈춘다."""
    try:
        draft, meta = load_evalset(f"{name}-draft", OWN_DIR)
    except FileNotFoundError:
        sys.exit(f"초안을 찾지 못했습니다: {OWN_DIR}/{name}-draft.jsonl\n"
                 "  4장 장 끝 과제(labs.make_evalset --docs …)로 먼저 "
                 "만드세요. 이름은 --name으로 맞춥니다.")
    except FrozenChangedError as e:
        sys.exit(str(e))
    try:
        docs = read_folder(Path(meta["docs"]))
        check_docs(draft, meta, docs)
    except (DocsError, FileNotFoundError) as e:
        sys.exit(f"초안을 만든 문서 폴더를 읽지 못했습니다: {e}")
    except DocsChangedError as e:
        sys.exit(str(e))
    return draft, meta, {d.id: d for d in docs}


def freeze(name: str, version: str, sheet: Path, reviewer: str) -> Path:
    if (OWN_DIR / f"{version}.jsonl").exists():
        sys.exit(f"{version}은 이미 동결했습니다. 고치려면 새 이름"
                 f"(예: --version {version}.1)으로 동결하세요.")
    if not sheet.exists():
        sys.exit(f"검토 시트를 찾지 못했습니다: {sheet}\n"
                 "  labs.make_evalset이 만든 CSV에 판정을 적어 두세요.")
    draft, meta, docs = open_draft(name)
    pool = {item.id: item for item in draft}
    try:
        items, tally = apply_review(read_review(sheet), pool, docs)
    except ReviewError as e:
        sys.exit(f"검토 시트를 반영하지 못했습니다: {e}")

    print("[검토] " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    c = counts(items)
    kinds = ", ".join(f"{k} {v}" for k, v in c["by_type"].items())
    print(f"[동결] {c['items']}문항({kinds}), 답 있음 {c['answerable']}")
    if c["answerable"] < FEW:
        print(f"[주의] 답 있는 문항이 {c['answerable']}개뿐이라 구간이 "
              "넓습니다. 문항을 늘리면 차이를 가르기 쉽습니다.")
    meta = meta | {"status": "frozen", "reviewer": reviewer,
                   "reviewed": date.today().isoformat(),
                   "review": dict(sorted(tally.items())),
                   "from": f"{name}-draft"}
    meta.pop("name", None)
    path = write_evalset(version, items, meta, OWN_DIR)
    print(f"[저장] {path}")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="내 문서 초안 동결")
    parser.add_argument("--name", required=True,
                        help="초안 이름(evalsets/own/<이름>-draft.jsonl)")
    parser.add_argument("--reviewer", required=True, help="검토한 사람")
    parser.add_argument("--sheet", type=Path,
                        help="검토 시트(기본: own/review/<이름>-review.csv)")
    parser.add_argument("--version", help="동결할 이름(기본: --name)")
    args = parser.parse_args()
    name = check_name(args.name)
    version = check_version(args.version or name)
    sheet = args.sheet or OWN_REVIEW_DIR / f"{name}-review.csv"
    freeze(name, version, sheet, args.reviewer)


if __name__ == "__main__":
    main()
