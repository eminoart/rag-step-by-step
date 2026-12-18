"""작업대 점검: uv run python -m ragkit.check

버전을 찍고, 생성·임베딩을 실제로 한 번씩 부른 뒤
같은 호출을 한 번 더 해서 캐시에서 나오는지 본다.
"""

import argparse
import platform
import sys
from importlib.metadata import version

from google.genai import errors

from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR, LOG_DIR, MissingApiKeyError
from ragkit.cost import CostLog
from ragkit.llm import GeminiLLM

PACKAGES = ["google-genai", "python-dotenv", "numpy"]
CACHE_FILE = CACHE_DIR / "ch00-check.jsonl"
QUESTION = "RAG를 한 문장으로 설명해 주세요."
SENTENCE = "연차는 반차 단위로 나눠 쓸 수 있습니다."


def print_versions() -> None:
    print("[버전]")
    print(f"  {'python':<14}{platform.python_version()}")
    for name in PACKAGES:
        print(f"  {name:<14}{version(name)}")


def run_calls(llm: CachedLLM, repeat: int, use_cache: bool) -> None:
    """생성 repeat번, 임베딩 두 번. 캐시를 쓰면 두 번째부터 캐시."""
    for i in range(repeat):
        attempt = 0 if use_cache else i  # 캐시를 끄면 매번 새 키
        answer = llm.generate(QUESTION, attempt=attempt)
    print("[답]")
    print(f"  {' '.join(answer.text.split())[:100]}")  # 한 줄로
    for _ in range(2):
        result = llm.embed([SENTENCE])
    print(f"[임베딩] 벡터 {len(result.vectors)}개, "
          f"길이 {len(result.vectors[0])}")


def print_calls(costs: CostLog) -> None:
    print("[호출]")
    for n, e in enumerate(costs.entries, 1):
        where = "캐시" if e.cached else "API "  # 화면 폭 맞춤
        print(
            f"  {n:>2} {e.kind:<8} {where} {e.seconds:7.3f}초  "
            f"입력 {_or_dash(e.input_tokens)} "
            f"출력 {_or_dash(e.output_tokens)}  ${e.usd:.6f}"
        )


def _or_dash(value: int | None) -> str:
    """응답에 토큰 수가 없으면 -로 찍는다."""
    return "-" if value is None else str(value)


def print_summary(costs: CostLog) -> None:
    s = costs.summary()
    print("[합계]")
    print(f"  API {s['api_calls']}회, 캐시 {s['cache_hits']}회")
    print(f"  토큰 입력 {s['input_tokens']}, 출력 {s['output_tokens']}")
    print(f"  추정 비용 ${s['usd']:.6f} (유료 단가 기준)")


def main() -> None:
    parser = argparse.ArgumentParser(description="작업대 점검")
    parser.add_argument("--repeat", type=int, default=2,
                        help="같은 질문을 몇 번 보낼지(기본 2)")
    parser.add_argument("--no-cache", action="store_true",
                        help="생성 호출마다 API를 부름")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat는 1 이상이어야 합니다")

    print_versions()
    CACHE_FILE.unlink(missing_ok=True)  # 키 확인은 매번 실제 호출로
    costs = CostLog(LOG_DIR / "costs.jsonl")
    llm = CachedLLM(GeminiLLM(), CACHE_FILE, costs)
    try:
        run_calls(llm, args.repeat, use_cache=not args.no_cache)
    except MissingApiKeyError as e:
        sys.exit(str(e))
    except errors.APIError as e:
        sys.exit(f"Gemini API 오류 {e.code}: {e.message}")
    print_calls(costs)
    print_summary(costs)


if __name__ == "__main__":
    main()
