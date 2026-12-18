"""작업대 점검(4단계): 공급자 인터페이스로 한 번씩 부르기."""

import platform
from importlib.metadata import version

from ragkit.llm import GeminiLLM

PACKAGES = ["google-genai", "python-dotenv"]
QUESTION = "RAG를 한 문장으로 설명해 주세요."
SENTENCE = "연차는 반차 단위로 나눠 쓸 수 있습니다."


def print_versions() -> None:
    print("[버전]")
    print(f"  {'python':<14}{platform.python_version()}")
    for name in PACKAGES:
        print(f"  {name:<14}{version(name)}")


def main() -> None:
    print_versions()
    llm = GeminiLLM()
    answer = llm.generate(QUESTION)
    print("[답]")
    print(f"  {' '.join(answer.text.split())[:100]}")  # 한 줄로
    print(f"  토큰 입력 {answer.usage.input_tokens}, "
          f"출력 {answer.usage.output_tokens}")
    result = llm.embed([SENTENCE])
    print(f"[임베딩] 벡터 {len(result.vectors)}개, "
          f"길이 {len(result.vectors[0])}")


if __name__ == "__main__":
    main()
