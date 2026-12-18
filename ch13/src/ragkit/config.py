"""모델 이름·경로·API 키 읽기를 한곳에 모은다."""

import os
import warnings
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

ANSWER_MODEL = "gemini-3.5-flash-lite"  # 답변용(싸고 빠름)
JUDGE_MODEL = "gemini-3.8-flash"  # 채점용(답변자보다 강하게, 6장)
SYNTH_MODEL = "gemini-3.8-flash"  # 평가 세트 합성용(답변 모델과 다르게, 4장)
# 두 번째 채점자: 다른 회사 모델(6장 결정 14). 날짜 스냅샷이 없어 별칭
GPT_JUDGE_MODEL = "gpt-6.2-sol"
# 사람 표본 10건을 사람 대신 매기는 세 번째 모델(7장 결정 day6-11)
ASTRA_MODEL = "gpt-6.2-astra"
# 13장 공급자 바꾸기: 로컬 Ollama 모델(Apache-2.0). 태그는 움직이므로
# 내려받은 모델의 다이제스트를 함께 고정한다(ollama list의 ID 앞 12자리)
OLLAMA_MODEL = "qwen3.5:2b"
OLLAMA_DIGEST = ("0689d44085e06d165161a8a9a1731344"
                 "278cfb5aade63a3c3dbdb48ab54b130a")
EMBED_MODEL = "gemini-embedding-2"
EMBED_DIM = 3072  # 임베딩 차원(gemini-embedding-2 기본값)

CACHE_DIR = Path("cache")  # 응답 캐시(커밋함)
LOG_DIR = Path("logs")  # 비용 로그(커밋 안 함)

KEY_HELP = """\
Gemini API 키를 찾지 못했습니다.
  1) .env.example 파일을 .env로 복사합니다.
  2) .env의 GEMINI_API_KEY= 뒤에 키를 붙여 넣습니다.
  3) 같은 폴더에서 다시 실행합니다.
코랩은 보안 비밀에 GEMINI_API_KEY를 넣고 노트북 첫 셀을 실행합니다."""


OPENAI_KEY_HELP = """\
OpenAI API 키를 찾지 못했습니다(6장 두 번째 채점자).
  1) .env.example 파일을 .env로 복사합니다(이미 있으면 그 파일).
  2) .env의 OPENAI_API_KEY= 뒤에 키를 붙여 넣습니다.
  3) 같은 폴더에서 다시 실행합니다.
키 발급: OpenAI 플랫폼의 API keys 화면."""


class MissingApiKeyError(RuntimeError):
    """키가 환경 변수에 없을 때."""


def read_api_key() -> str:
    """환경 변수(.env 포함)에서 키를 읽는다. 코드에 키를 두지 않는다."""
    load_dotenv(find_dotenv(usecwd=True))
    gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    google = os.environ.get("GOOGLE_API_KEY", "").strip()
    if gemini and google and gemini != google:
        # SDK와 같은 규칙: 둘 다 있으면 GOOGLE_API_KEY가 이긴다
        warnings.warn(
            "GEMINI_API_KEY와 GOOGLE_API_KEY가 모두 있어 "
            "GOOGLE_API_KEY를 씁니다. 하나만 두세요.",
            stacklevel=2,
        )
    key = google or gemini
    if not key:
        raise MissingApiKeyError(KEY_HELP)
    return key


def has_api_key() -> bool:
    """키가 있는지만 확인한다(테스트 건너뛰기용)."""
    try:
        read_api_key()
    except MissingApiKeyError:
        return False
    return True


def read_openai_key() -> str:
    """OpenAI 키를 읽는다. Gemini 키와 같은 방식(.env 또는 환경 변수)."""
    load_dotenv(find_dotenv(usecwd=True))
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise MissingApiKeyError(OPENAI_KEY_HELP)
    return key


def has_openai_key() -> bool:
    try:
        read_openai_key()
    except MissingApiKeyError:
        return False
    return True
