"""실습 명령이 같이 쓰는 준비물: 캐시 붙은 Gemini, 오류 안내."""

import sys
from contextlib import contextmanager
from pathlib import Path

from google.genai import errors

from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR, LOG_DIR, MissingApiKeyError
from ragkit.cost import CostLog
from ragkit.embed import OpenModelError
from ragkit.eval.judge import GptError
from ragkit.llm import GeminiLLM, OllamaError
from ragkit.rerank import RerankerError


def cached_gemini(
    name: str, llm: GeminiLLM | None = None, costs: CostLog | None = None,
    reuse: tuple[str, ...] = (), compact: bool = False,
    gz: bool = False,
) -> CachedLLM:
    """cache/<name>.jsonl에 캐시하는 Gemini. name은 장-용도.

    llm을 주면 설정을 바꾼 Gemini를, costs를 주면 비용 로그를 같이 쓴다.
    reuse에 앞 장 캐시 이름을 주면 거기 있는 답도 꺼내 쓴다(4장).
    compact면 벡터를 줄여 저장한다(7장, 청크가 많아 캐시가 커서).
    gz면 cache/<name>.jsonl.gz에 gzip으로 저장한다(7장 임베딩).
    """
    costs = costs or CostLog(LOG_DIR / "costs.jsonl")
    old = tuple(CACHE_DIR / f"{n}.jsonl" for n in reuse)
    path = CACHE_DIR / (f"{name}.jsonl" + (".gz" if gz else ""))
    return CachedLLM(llm or GeminiLLM(), path, costs, old, compact)


def print_cost(llm: CachedLLM) -> None:
    s = llm.costs.summary()
    print(f"[비용] API {s['api_calls']}회, 캐시 {s['cache_hits']}회, "
          f"추정 ${s['usd']:.6f}")


def read_doc(path: Path) -> str:
    """문서 파일을 읽는다. 없으면 경로와 해결법만 찍고 멈춘다."""
    try:
        return path.read_text("utf-8")
    except FileNotFoundError:
        sys.exit(
            f"문서 파일을 찾지 못했습니다: {path}\n"
            f"  지금 폴더: {Path.cwd()}\n"
            "  경로는 지금 폴더 기준입니다. pyproject.toml이 있는\n"
            "  프로젝트 폴더로 옮겨 가서 다시 실행하세요."
        )


def require_dir(path: Path) -> Path:
    """폴더가 없으면 경로와 해결법만 찍고 멈춘다."""
    if not path.is_dir():
        sys.exit(
            f"폴더를 찾지 못했습니다: {path}\n"
            f"  지금 폴더: {Path.cwd()}\n"
            "  pyproject.toml이 있는 프로젝트 폴더에서 실행하세요."
        )
    return path


@contextmanager
def friendly_errors():
    """키가 없거나 API가 거절하면 긴 오류 대신 안내만 찍는다."""
    try:
        yield
    except MissingApiKeyError as e:
        sys.exit(str(e))
    except errors.APIError as e:
        sys.exit(f"Gemini API 오류 {e.code}: {e.message}")
    except GptError as e:  # 6장 두 번째 채점자(OpenAI)
        sys.exit(str(e))
    except RerankerError as e:  # 9장 리랭커 설치·내려받기
        sys.exit(str(e))
    except OpenModelError as e:  # 11장 오픈 임베딩 설치·내려받기
        sys.exit(str(e))
    except OllamaError as e:  # 13장 로컬 공급자
        sys.exit(str(e))
