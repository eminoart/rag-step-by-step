"""모델 이름·경로·API 키 읽기를 한곳에 모은다."""

import os
import warnings
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

ANSWER_MODEL = "gemini-3.5-flash-lite"  # 답변용(싸고 빠름)
JUDGE_MODEL = "gemini-3.8-flash"  # 채점용(답변자보다 강하게, 6장)
SYNTH_MODEL = "gemini-3.8-flash"  # 평가 세트 합성용(답변 모델과 다르게, 4장)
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
