"""작업대 점검(5단계): 같은 호출을 두 번, 두 번째는 캐시에서."""

import platform
import time
from importlib.metadata import version

from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR
from ragkit.llm import GeminiLLM

PACKAGES = ["google-genai", "python-dotenv"]
CACHE_FILE = CACHE_DIR / "ch00-check.jsonl"
QUESTION = "RAG를 한 문장으로 설명해 주세요."
SENTENCE = "연차는 반차 단위로 나눠 쓸 수 있습니다."


def print_versions() -> None:
    print("[버전]")
    print(f"  {'python':<14}{platform.python_version()}")
    for name in PACKAGES:
        print(f"  {name:<14}{version(name)}")


def timed(label: str, call):
    """call()에 걸린 시간을 찍고 결과를 돌려준다."""
    start = time.perf_counter()
    result = call()
    print(f"  {label:<10}{time.perf_counter() - start:7.3f}초")
    return result


def main() -> None:
    print_versions()
    CACHE_FILE.unlink(missing_ok=True)  # 키 확인은 매번 실제 호출로
    llm = CachedLLM(GeminiLLM(), CACHE_FILE)
    print("[호출]")
    for n in (1, 2):
        answer = timed(f"생성 {n}회", lambda: llm.generate(QUESTION))
    for n in (1, 2):
        timed(f"임베딩 {n}회", lambda: llm.embed([SENTENCE]))
    print("[답]")
    print(f"  {' '.join(answer.text.split())[:100]}")  # 한 줄로


if __name__ == "__main__":
    main()
