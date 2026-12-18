"""문서 36개를 사실표와 대조한다(2장, 키 필요 없음).

uv run python -m ragkit.labs.check_docs

1) 사실표의 문서가 모두 있는가  2) 사실(value)이 문서에 있는가
3) 사실표에 없는 숫자가 문서에 있는가  4) '답 없음' 주제가 없는가
5) 가상 표기가 본문이 아니라 메타데이터에만 있는가
"""

import sys
from pathlib import Path

from ragkit.facts import (
    DocSpec, FactTable, contains, load_facts, numbers_with_unit,
)
from ragkit.pipeline import Doc, read_docs

DATA_DIR = Path("data")
POLICY_DIR = DATA_DIR / "policy"


def stray_numbers(doc: Doc, spec: DocSpec) -> set[str]:
    """문서 속 숫자 중 그 문서 사실표에 없는 것."""
    body = doc.text
    for value in spec.meta.values():
        body = body.replace(value, "")  # 문서 번호·시행일 같은 메타
    allowed = set()
    for fact in spec.facts:
        allowed |= numbers_with_unit(fact.text)
    return numbers_with_unit(body) - allowed


def find_problems(docs: list[Doc], table: FactTable) -> list[str]:
    by_id = {doc.id: doc for doc in docs}
    problems = []
    for spec in table.docs:
        doc = by_id.get(spec.id)
        if doc is None:
            problems.append(f"{spec.id}: 문서 없음 ({spec.file})")
            continue
        for fact in spec.facts:
            if not contains(doc.text, fact.value):
                problems.append(
                    f"{spec.id}: 사실 없음 {fact.key} '{fact.value}'"
                )
        for number in sorted(stray_numbers(doc, spec)):
            problems.append(f"{spec.id}: 사실표 밖 숫자 '{number}'")
        if "가상" in doc.text:
            problems.append(f"{spec.id}: 본문에 가상 표기")
    for topic in table.no_answer:
        for doc in docs:
            for word in topic["words"]:
                if word in doc.text:
                    problems.append(
                        f"{doc.id}: 답 없음 주제 '{topic['topic']}'"
                    )
    extra = set(by_id) - {spec.id for spec in table.docs}
    problems += [f"{doc_id}: 사실표에 없는 문서" for doc_id in extra]
    return problems


def print_summary(docs: list[Doc], table: FactTable) -> None:
    kinds = {}
    for spec in table.docs:
        kinds[spec.kind] = kinds.get(spec.kind, 0) + 1
    html = sum(spec.file.endswith(".html") for spec in table.docs)
    chars = sum(len(doc.text) for doc in docs)
    facts = sum(len(spec.facts) for spec in table.docs)
    print(f"[문서] {len(docs)}개 (md {len(docs) - html}, html {html}), "
          f"본문 {chars:,}자")
    print("  " + ", ".join(f"{k} {n}" for k, n in kinds.items()))
    print(f"[사실표] 사실 {facts}개, 답 없음 주제 {len(table.no_answer)}개")


def main() -> None:
    table = load_facts(DATA_DIR / "facts.toml")
    docs = read_docs(POLICY_DIR)
    print_summary(docs, table)
    problems = find_problems(docs, table)
    for problem in problems:
        print(f"  문제: {problem}")
    if problems:
        sys.exit(f"[대조] 문제 {len(problems)}건")
    print("[대조] 문제 0건: 사실 모두 있음, 사실표 밖 숫자 없음, "
          "답 없음 주제 없음, 본문에 가상 표기 없음")


if __name__ == "__main__":
    main()
