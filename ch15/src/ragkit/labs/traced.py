"""질문 하나를 추적하며 답한다(13장): 트레이스 한 줄을 본다.

uv run python -m ragkit.labs.traced "질문"
uv run python -m ragkit.labs.traced "질문" --keep-text  # 원문도 남김

트레이스는 logs/traces.jsonl에 한 줄씩 덧붙는다(커밋 안 함). 기본은
질문 원문 대신 해시·길이만 남긴다. 응답 캐시에 있는 질문(평가 세트
등)은 키 없이 돌고, 처음 보는 질문은 키가 있어야 한다.
"""

import argparse
import json

from ragkit.config import LOG_DIR
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.ops import PROVIDERS, pipeline
from ragkit.labs.techdocs import prepare
from ragkit.obs import Tracer

TRACE_LOG = LOG_DIR / "traces.jsonl"


def stage_line(row: dict) -> str:
    names = {"embed": "질의 임베딩", "search": "검색", "generate": "생성"}
    parts = [f"{names[s['name']]} {s['ms']:,.1f}ms" for s in row["spans"]]
    return " · ".join(parts) + f" = 끝에서 끝까지 {row['ms']:,.1f}ms"


def main() -> None:
    parser = argparse.ArgumentParser(description="질문 하나 추적")
    parser.add_argument("question")
    parser.add_argument("--keep-text", action="store_true",
                        help="질문 원문도 트레이스에 남긴다(명시할 때만)")
    parser.add_argument("--provider", choices=PROVIDERS,
                        default="gemini")
    args = parser.parse_args()
    setup = prepare()
    tracer = Tracer(TRACE_LOG, keep_text=args.keep_text)
    p = pipeline(setup, args.provider, tracer)
    with friendly_errors():
        answer, row = p.ask(args.question)
    print(f"[답] {answer.text()}")
    print("[트레이스] " + json.dumps(row, ensure_ascii=False))
    print(f"[단계] {stage_line(row)}")
    if all(s["calls"] == 0 for s in row["spans"]):
        print("  응답 캐시에서 꺼낸 답이라 API 시간이 빠져 있다. 실제로 "
              "부른 시간은 labs.latency 기록으로 본다")
    print(f"[저장] {TRACE_LOG}에 한 줄 덧붙임"
          + ("(원문 포함)" if args.keep_text else "(원문 없음)"))
    print_cost(setup.log)


if __name__ == "__main__":
    main()
