"""질문 10개를 '문서 없이'와 'v0'로 물어 답을 나란히 저장한다(2장).

uv run python -m ragkit.labs.baseline              # 판정 표
uv run python -m ragkit.labs.baseline --show q04   # 한 문항 자세히
uv run python -m ragkit.labs.baseline --no-review  # 사람이 고치기 전

답은 runs/ch02-baseline.jsonl에 남는다. 판정은 사실표로 매긴 초안이다.
사람이 고친 판정은 data/questions/ch02-review.toml에 적으면 덮어쓴다.
--no-review는 그 파일을 읽지 않고 자동 판정만 보인다(저장하지 않음).
"""

import argparse
import json
import tomllib
import unicodedata
from dataclasses import asdict
from pathlib import Path

from ragkit.facts import load_facts
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME, POLICY_DIR, build_index
from ragkit.labs.verdict import judge
from ragkit.pipeline import (
    SYSTEM, PipelineConfig, answer, read_docs, search,
)

QUESTIONS = Path("data/questions/ch02.jsonl")
REVIEW_FILE = Path("data/questions/ch02-review.toml")
RUN_FILE = Path("runs/ch02-baseline.jsonl")
MODES = ["문서 없이", "v0"]
TYPES = {"demo": "데모", "real": "실제"}


def load_questions(path: Path = QUESTIONS) -> list[dict]:
    lines = path.read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def run(llm, questions: list[dict], config: PipelineConfig) -> list[dict]:
    """질문마다 두 방식으로 묻고 자동 판정 초안을 붙인다."""
    table = load_facts()
    docs = {doc.id: doc for doc in read_docs(POLICY_DIR)}
    vectors, chunks = build_index(llm, config)
    rows = []
    for q in questions:
        plain = llm.generate(q["question"], system=SYSTEM)
        hits = search(llm, q["question"], vectors, chunks, config.top_k)
        rag = answer(llm, q["question"], hits)
        for mode, result, used in [("문서 없이", plain, None),
                                   ("v0", rag, hits)]:
            verdict = judge(q, result.text, table, docs, used)
            rows.append({
                "id": q["id"], "type": q["type"], "mode": mode,
                "question": q["question"], "answer": result.text,
                "hits": [_hit_row(h) for h in used or []],
                **asdict(verdict), "checked_by": "자동",
            })
    return rows


def _hit_row(hit) -> dict:
    c = hit.chunk
    return {"doc_id": c.doc_id, "start": c.start, "end": c.end,
            "score": round(hit.score, 4)}


def apply_review(rows: list[dict], path: Path = REVIEW_FILE) -> list[dict]:
    """사람이 확인한 판정으로 덮어쓴다."""
    if not path.exists():
        return rows
    reviews = tomllib.loads(path.read_text("utf-8")).get("review", [])
    by_key = {(r["id"], r["mode"]): r for r in reviews}
    for row in rows:
        review = by_key.get((row["id"], row["mode"]))
        if review:
            for field in ("label", "correct", "cause", "note"):
                if field in review:
                    row[field] = review[field]
            row["review"] = False
            row["checked_by"] = "사람"
    return rows


def save_rows(rows: list[dict], path: Path = RUN_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def pad(text: str, width: int) -> str:
    """한글은 두 칸으로 세어 표 칸을 맞춘다."""
    used = sum(
        2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text
    )
    return text + " " * max(width - used, 0)


def mark(row: dict) -> str:
    """판정 뒤에 붙는 표시: ?는 사람 확인 필요, *는 사람이 고친 것."""
    if row["checked_by"] == "사람":
        return row["label"] + "*"
    return row["label"] + ("?" if row["review"] else "")


def print_table(questions: list[dict], rows: list[dict]) -> None:
    by_key = {(r["id"], r["mode"]): r for r in rows}
    print("[질문]")
    for q in questions:
        print(f"  {q['id']} {TYPES[q['type']]}  {q['question']}")
    print("[판정 초안] ?는 사람 확인 필요, *는 사람이 고친 판정")
    print("  " + pad("문항", 6) + pad("유형", 6) + pad("문서 없이", 14)
          + pad("v0", 14) + pad("v0 원인", 9) + "v0 근거")
    for q in questions:
        plain, rag = by_key[(q["id"], "문서 없이")], by_key[(q["id"], "v0")]
        print("  " + pad(q["id"], 6) + pad(TYPES[q["type"]], 6)
              + pad(mark(plain), 14) + pad(mark(rag), 14)
              + pad(rag["cause"], 9) + rag["evidence"])


def print_scores(questions: list[dict], rows: list[dict]) -> None:
    print("[정답 수] 문서 없이 / v0")
    for kind in ["demo", "real"]:
        ids = {q["id"] for q in questions if q["type"] == kind}
        scores = [
            sum(r["correct"] for r in rows
                if r["id"] in ids and r["mode"] == mode)
            for mode in MODES
        ]
        print(f"  {TYPES[kind]}형 {len(ids)}문항: "
              f"{scores[0]} / {scores[1]}")
    causes = [r["cause"] for r in rows if r["mode"] == "v0"
              and not r["correct"]]
    print(f"[v0 틀린 원인] 검색 {causes.count('검색')}, "
          f"답변 {causes.count('답변')}")


def show(question: dict, rows: list[dict]) -> None:
    print(f"[{question['id']}] {question['question']}")
    print(f"  기대 답: {question['expected']}")
    for row in rows:
        if row["id"] != question["id"]:
            continue
        print(f"--- {row['mode']}: {mark(row)} {row['note']}")
        for hit in row["hits"]:
            print(f"  {hit['doc_id']} {hit['start']}–{hit['end']} "
                  f"{hit['score']:.3f}")
        for line in row["answer"].strip().splitlines():
            print(f"    {line}")


def main() -> None:
    parser = argparse.ArgumentParser(description="문서 없이 대 v0")
    parser.add_argument("--show", help="자세히 볼 문항 id(예: q04)")
    parser.add_argument("--no-review", action="store_true",
                        help="사람이 고친 판정을 빼고 자동 판정만")
    args = parser.parse_args()

    questions = load_questions()
    llm = cached_gemini(CACHE_NAME)
    with friendly_errors():
        rows = run(llm, questions, PipelineConfig())
    if not args.no_review:
        rows = apply_review(rows)
        save_rows(rows)
    if args.show:
        by_id = {q["id"]: q for q in questions}
        show(by_id[args.show], rows)
    else:
        print_table(questions, rows)
        print_scores(questions, rows)
    if args.no_review:
        print(f"[저장] 안 함(--no-review), {RUN_FILE}은 그대로")
    else:
        print(f"[저장] {RUN_FILE}")
    print_cost(llm)


if __name__ == "__main__":
    main()
