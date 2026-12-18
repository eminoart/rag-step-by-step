"""질문 하나를 보내 답과 토큰 수를 본다(1장).

uv run python -m ragkit.labs.ask "질문"
uv run python -m ragkit.labs.ask "질문" --doc data/policy/leave.md
uv run python -m ragkit.labs.ask "질문" --times 5
"""

import argparse
from pathlib import Path

from ragkit.cache import CachedLLM
from ragkit.labs.common import (
    cached_gemini, friendly_errors, print_cost, read_doc,
)
from ragkit.llm import Generation

SYSTEM = (
    "당신은 윤슬웍스(가상의 회사) 직원의 질문에 답하는 "
    "사내 규정 도우미입니다. 한국어로 짧게 답합니다."
)


def build_prompt(question: str, doc: str | None = None) -> str:
    """문서가 있으면 질문 앞에 붙인다(RAG의 '넣기' 단계)."""
    if doc is None:
        return question
    return (
        "아래 문서를 근거로 답하세요.\n\n"
        f"[문서]\n{doc}\n\n[질문]\n{question}"
    )


def ask(
    llm: CachedLLM, question: str, doc: str | None = None, times: int = 1
) -> list[Generation]:
    """같은 질문을 times번 보낸다. 시도마다 캐시 키가 다르다."""
    prompt = build_prompt(question, doc)
    return [
        llm.generate(prompt, system=SYSTEM, attempt=i)
        for i in range(times)
    ]


def print_answers(answers: list[Generation]) -> None:
    for n, answer in enumerate(answers, 1):
        usage = answer.usage
        print(f"[{n}] 입력 {usage.input_tokens} · "
              f"출력 {usage.output_tokens} 토큰")
        for line in answer.text.strip().splitlines():
            print(f"    {line}")
    if len(answers) > 1:
        distinct = len({a.text.strip() for a in answers})
        print(f"[같은 질문 {len(answers)}번] 서로 다른 답 {distinct}개")


def main() -> None:
    parser = argparse.ArgumentParser(description="질문 하나 보내기")
    parser.add_argument("question")
    parser.add_argument("--doc", type=Path, help="프롬프트에 넣을 문서")
    parser.add_argument("--times", type=int, default=1,
                        help="같은 질문을 몇 번 보낼지")
    args = parser.parse_args()
    doc = read_doc(args.doc) if args.doc else None

    llm = cached_gemini("ch01-ask")
    with friendly_errors():
        answers = ask(llm, args.question, doc, args.times)
    print_answers(answers)
    print_cost(llm)


if __name__ == "__main__":
    main()
