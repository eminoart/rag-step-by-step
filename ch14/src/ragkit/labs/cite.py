"""질문 하나를 근거 달고 답하기로: 번호 붙인 청크 → 받은 글 → 검사(5장).

uv run python -m ragkit.labs.cite "내일 반차 써도 돼요?"
uv run python -m ragkit.labs.cite "내일 반차 써도 돼요?" --prompt json
uv run python -m ragkit.labs.cite "회사에서 주차 지원 돼요?" --threshold 0.69

--prompt: instruct(① 지시만, 기본)·example(② 예시)·json(③ 구조화
출력)·json-first(④ 결론 먼저). --show-prompt를 주면 보내는 프롬프트를
모두 찍는다. 평가 세트 문항은 캐시에서 키 없이 재생된다.
"""

import argparse

from ragkit.cost import CostLog
from ragkit.config import LOG_DIR
from ragkit.generate import PROMPTS, answer_with_citations, build_prompt
from ragkit.labs.answer_runs import K, NAMES, answer_llm
from ragkit.labs.common import friendly_errors, print_cost, require_dir
from ragkit.labs.rag import POLICY_DIR
from ragkit.pipeline import (
    PipelineConfig, embed_chunks, read_docs, search, split_chunks,
)


def print_hits(hits, titles) -> None:
    print(f"[검색] 상위 {len(hits)}개(번호 = 프롬프트의 청크 번호)")
    for n, hit in enumerate(hits, 1):
        c = hit.chunk
        print(f"  [{n}] {c.doc_id} {titles[c.doc_id]} {c.start}–{c.end} "
              f"유사도 {hit.score:.3f}")


def print_answer(a) -> None:
    if a.stage == "score":
        print("[점수 거절] 1위 점수가 임계값보다 낮아 LLM을 부르지 않음")
    else:
        if a.first:  # 검사에 걸려 다시 받았다
            print(f"[첫 시도(검사 실패)]\n{a.first.strip()}")
        print(f"[받은 글]\n{a.raw.strip()}")
        print("[읽은 문장]")
        for n, s in enumerate(a.sentences, 1):
            marks = "".join(f"[{c}]" for c in s.citations) or "(인용 없음)"
            print(f"  {n}. {s.text}  {marks}")
        problems = ", ".join(a.problems) or "문제 없음"
        print(f"[검사] {problems}, 재시도 {a.retries}회")
    stage = {"score": "점수 거절(검색 점수)", "llm": "LLM 거절",
             "check": "검증 실패(다시 받아도 검사에 걸림)"}.get(a.stage)
    print(f"[거절] {'예, ' + stage if a.refused else '아니요'}")
    print(f"[답] {a.text()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="근거 달고 답하기")
    parser.add_argument("question")
    parser.add_argument("--prompt", choices=PROMPTS, default="instruct")
    parser.add_argument("--threshold", type=float,
                        help="점수 거절: 1위 점수가 이보다 낮으면 거절")
    parser.add_argument("--show-prompt", action="store_true")
    args = parser.parse_args()
    llm = answer_llm(args.prompt, CostLog(LOG_DIR / "costs.jsonl"))
    docs = read_docs(require_dir(POLICY_DIR))
    titles = {d.id: d.title for d in docs}
    chunks = split_chunks(docs, PipelineConfig())
    with friendly_errors():
        vectors = embed_chunks(llm, chunks)
        hits = search(llm, args.question, vectors, chunks, K)
        print(f"[안] {NAMES[args.prompt]}")
        print_hits(hits, titles)
        if args.show_prompt:
            prompt = build_prompt(args.prompt, args.question, hits, titles)
            print(f"[프롬프트] {len(prompt)}자\n{prompt}")
        a = answer_with_citations(llm, args.prompt, args.question, hits,
                                  titles, args.threshold)
    print_answer(a)
    print_cost(llm)


if __name__ == "__main__":
    main()
