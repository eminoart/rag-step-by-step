"""검색은 맞았는데 답이 틀린 문항 목록(4장, 답변 채점은 6장).

uv run python -m ragkit.labs.answer_check

v0로 답을 받고(상위 5개 청크, 2장 프롬프트) 2장 사실표 판정으로
매긴다. LLM 판정은 쓰지 않는다. 사실표 키가 없는 문항은 판정하지
못해 따로 센다. 답은 cache/ch04-answers.jsonl(2장 문항은 ch02-rag)에서.

2장 사실표는 10문항에 맞춰 같은 뜻 표현(also)을 적어 두었다. 60문항에
쓰려고 두 가지만 넓힌다(2장 verdict.py는 그대로):
- 사실 값의 '숫자+단위'(예: '연 10만 원' → '10만')도 같은 뜻으로 받는다.
- 답에서 굵은 글씨·'문서 1' 같은 출처 번호를 지우고, '2027년 1월 1일'을
  문서와 같은 '2027-01-01'로 바꾼 뒤 판정한다.
2장 문항은 사람이 고친 판정(data/questions/ch02-review.toml, v0)을 쓴다.
"""

import argparse
import re
import tomllib
from collections import Counter
from dataclasses import replace

from ragkit.eval.harness import answerable, question_matrix, retrieve
from ragkit.eval.retrieval_metrics import score_item
from ragkit.facts import FactTable, load_facts, numbers_with_unit
from ragkit.labs.baseline import REVIEW_FILE
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.evaluate import EVAL_CACHE, evalset_option, open_evalset
from ragkit.labs.rag import CACHE_NAME, POLICY_DIR
from ragkit.labs.verdict import judge
from ragkit.pipeline import (
    PipelineConfig, answer, embed_chunks, read_docs, split_chunks,
)

K = 5  # 2장 v0와 같이 상위 5개를 답에 넣는다


def loose_facts(table: FactTable) -> FactTable:
    """사실마다 숫자+단위 핵심을 also에 더한 사본."""
    docs = []
    for doc in table.docs:
        facts = [replace(f, also=f.also + tuple(numbers_with_unit(f.value)))
                 for f in doc.facts]
        docs.append(replace(doc, facts=facts))
    return FactTable(docs, table.no_answer)


def plain_answer(text: str) -> str:
    """판정 전에 답을 문서 표기에 맞춘다."""
    text = text.replace("**", "")
    text = re.sub(r"\[?문서\s*\d+\]?", "", text)  # (문서 1, 제5조) 같은 출처
    return re.sub(
        r"(\d{4})년\s*(\d{1,2})월\s*(\d{1,2})일",
        lambda m: f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}", text)


def as_question(item) -> dict:
    """2장 판정(verdict.judge)이 읽는 모양으로."""
    return {"id": item.id, "answerable": item.answerable,
            "facts": item.facts, "outdated": item.outdated,
            "docs": sorted({e.doc_id for e in item.evidence}),
            "expect": item.expect}


def human_reviews() -> dict[str, dict]:
    """2장에서 사람이 고친 v0 판정(문항 id → 판정)."""
    data = tomllib.loads(REVIEW_FILE.read_text("utf-8"))
    return {r["id"]: r for r in data.get("review", [])
            if r["mode"] == "v0"}


def reader_note(note: str) -> str:
    """사람 판정 메모에서 편집 기록 '작가 확인(날짜, 결정 …)'을 뺀다."""
    return re.sub(r"\.?\s*작가 확인\([^)]*\)", "", note).strip()


def check(llm, items, chunks, vectors, table, docs) -> list[dict]:
    rankings = retrieve(question_matrix(llm, items), vectors, chunks, K)
    rows = []
    for item, hits in zip(items, rankings):
        recall = score_item([h.chunk for h in hits], item.evidence,
                            chunks)[f"recall@{K}"]
        row = {"item": item, "recall": recall, "label": "판정 불가",
               "review": False, "note": "사실표 키 없음"}
        if item.facts:
            text = answer(llm, item.question, hits).text
            v = judge(as_question(item), plain_answer(text), table, docs,
                      hits)
            row |= {"label": v.label, "review": v.review, "note": v.note,
                    "correct": v.correct, "answer": text}
        rows.append(row)
    for row in rows:  # 2장 문항은 사람 판정으로 덮어쓴다(표시 *)
        human = human_reviews().get(row["item"].id)
        if human and "answer" in row:
            note = "사람 판정: " + reader_note(human["note"])
            row |= {"label": human["label"] + "*", "review": False,
                    "correct": human["correct"], "note": note}
    return rows


def print_summary(rows: list[dict]) -> None:
    judged = [r for r in rows if r["label"] != "판정 불가"]
    found = [r for r in judged if r["recall"] == 1]
    wrong = [r for r in found if not r["correct"]]
    labels = Counter(r["label"] + ("?" if r["review"] else "")
                     for r in judged)
    print(f"[판정] 답 있음 {len(rows)}문항 중 사실표로 판정 {len(judged)}"
          f"(판정 불가 {len(rows) - len(judged)}): "
          + ", ".join(f"{k} {v}" for k, v in labels.most_common()))
    print(f"[검색은 맞음] Recall@{K} = 1인 문항 {len(found)}개 중 "
          f"답이 틀린 문항 {len(wrong)}개")
    for r in wrong:
        item = r["item"]
        mark = "?" if r["review"] else ""
        print(f"  {item.id} {item.tags['type']:<5} {r['label']}{mark}  "
              f"{item.question}")
        first = " ".join(r["answer"].split())[:60]
        print(f"      답: {first}…  ({r['note'] or '-'})")


def main() -> None:
    parser = argparse.ArgumentParser(description="검색은 맞고 답이 틀린 문항")
    evalset_option(parser)
    args = parser.parse_args()
    items, meta = open_evalset(args.evalset)
    items = answerable(items)
    llm = cached_gemini("ch04-answers", reuse=(CACHE_NAME, EVAL_CACHE))
    docs = {d.id: d for d in read_docs(POLICY_DIR)}
    chunks = split_chunks(list(docs.values()), PipelineConfig())
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        table = loose_facts(load_facts())
        rows = check(llm, items, chunks, vectors, table, docs)
    print(f"[평가 세트] {meta['name']}, 답변 {llm.model}, 상위 {K}개")
    print_summary(rows)
    unsure = [r for r in rows if r["review"]]
    print(f"[사람 확인 필요] {len(unsure)}개")
    for r in unsure:
        print(f"  {r['item'].id} {r['label']}?  {r['note']}")
    print("[표시] *: 2장에서 사람이 고친 판정, ?: 사실표 규칙이 애매해 "
          "사람이 볼 판정(답 채점은 6장)")
    print_cost(llm)


if __name__ == "__main__":
    main()
