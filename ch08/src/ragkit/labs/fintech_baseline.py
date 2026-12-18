"""1부 최종 파이프라인을 핀테크 문서에 그대로 돌린다(7장 기준선 ①).

uv run python -m ragkit.labs.fintech_baseline

읽기·청크(500/100)·임베딩·검색(상위 5개)·답(③ 구조화 출력)·채점
(judge-v2)이 모두 1부 최종 그대로다. 1부 read_docs는 PDF를 읽지 않아
근거가 PDF에만 있는 문항은 검색조차 되지 않는다.
"""

from collections import Counter

from ragkit import pipeline
from ragkit.eval.fintech_set import load_fin_facts
from ragkit.labs.fintech import (
    BASELINE, FACTS_FILE, FIN_DIR, answer_rate, answer_run, costs,
    grade_run, judge, mean_ci, open_fintech, print_cost, search_run,
    search_scores,
)


def main() -> None:
    items, meta = open_fintech()
    print(f"[평가 세트] {meta['name']}({meta['status']}): "
          f"{meta['counts']['items']}문항(답 있음 "
          f"{meta['counts']['answerable']}·답 없음 "
          f"{meta['counts']['unanswerable']})")
    files = Counter(p.suffix for p in FIN_DIR.iterdir())
    read = pipeline.read_docs(FIN_DIR)
    print(f"[읽기] 파일 {sum(files.values())}개(md {files['.md']}·html "
          f"{files['.html']}·pdf {files['.pdf']}) 중 1부 read_docs가 읽은 "
          f"문서 {len(read)}개(PDF {files['.pdf']}개는 건너뜀)")
    fin_docs, _, _ = load_fin_facts(FACTS_FILE)
    log = costs()
    run = search_run(BASELINE, items, log)
    answer_run(run)
    grade_run(judge(log), run)
    fmt = {i.id: fin_docs[i.evidence[0].doc_id]["format"]
           for i in items if i.evidence}
    groups = {"답 있음 전체": set(fmt),
              "근거가 PDF": {i for i, f in fmt.items() if f == "pdf"},
              "근거가 md·html": {i for i, f in fmt.items() if f != "pdf"}}
    recall = {r["id"]: r["scores"]["recall@5"] for r in search_scores(run)}
    print(f"[{BASELINE.name}] 청크 {len(run.chunks)}개(500/100), "
          "상위 5개, 답변 ③ 구조화 출력, 채점 judge-v2")
    print("| 묶음 | 문항 | Recall@5 | 정답성 |")
    print("|---|---|---|---|")
    for name, ids in groups.items():
        values = [recall[i] for i in sorted(ids)]
        print(f"| {name} | {len(ids)} | {mean_ci(values)} | "
              f"{answer_rate(run.grades, 'correct', ids)} |")
    pdf = groups["근거가 PDF"]
    in_top = sum(any(h.chunk.doc_id in pdf_docs(fin_docs)
                     for h in run.ranked[i]) for i in pdf)
    rows = {r.item.id: r for r in run.rows}
    refused = sum(rows[i].refused for i in pdf)
    print(f"[PDF 근거 {len(pdf)}문항] 상위 10개에 PDF 청크가 든 문항 "
          f"{in_top}개, 거절 {refused}, 답함 {len(pdf) - refused}")
    no = [r for r in run.rows if not r.item.answerable]
    print(f"[답 없음 {len(no)}문항] 거절 {sum(r.refused for r in no)}")
    example(run, pdf)
    print_cost(log)


def pdf_docs(fin_docs: dict) -> set[str]:
    return {d for d, info in fin_docs.items() if info["format"] == "pdf"}


def example(run, pdf: set[str]) -> None:
    """근거가 PDF인 표 근거 문항 하나: 답과 인용한 문서."""
    for row in run.rows:
        item = row.item
        if item.id in pdf and item.tags.get("table"):
            e = item.evidence[0]
            print(f"[예] {item.id} {item.question}")
            print(f"  기대: {e.value}({e.doc_id} {e.where})")
            print(f"  답: {row.text}")
            hits = run.hits(item)
            print("  넣은 청크: " + ", ".join(h.chunk.doc_id for h in hits))
            return


if __name__ == "__main__":
    main()
