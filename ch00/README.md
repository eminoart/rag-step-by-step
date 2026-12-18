# 0장. 실습 환경: uv·VS Code·코랩 작업대와 Gemini 키, 갈아 끼울 수 있는 LLM 호출

실습 장소: 내 PC(uv·VS Code) + 구글 코랩(GPU 확인)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `_steps/` — 본문 단계마다의 중간 상태(본문이 이 파일을 가리킬 때 씀)
- `notebooks/` — 구글 코랩 노트북
- `scripts/` — 데이터를 받거나 만드는 스크립트
- `src/` — ragkit 패키지(이 장까지 만든 코드)
- `tests/` — 테스트(`uv run pytest`)
- `check.sh` — 이 장 명령을 차례로 돌려 확인하는 스크립트(macOS·리눅스, `bash check.sh`)
- `pyproject.toml` — 프로젝트 설정과 의존성
- `uv.lock` — 고정한 패키지 버전(`uv sync --locked`가 읽음)

## 쓰는 법

1. 이 폴더에서 바로 시작합니다. 코드·데이터·응답 캐시·`uv.lock`이 다 들어 있어 앞 장 폴더가 필요 없습니다.
2. 이 폴더에서 `uv sync --locked`로 설치합니다.
3. 본문의 `uv run …` 명령을 차례로 실행합니다. API 키가 없어도 `cache/`의 응답 캐시로 책과 같은 결과를 재생합니다(0원).

키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. `.env`는 커밋하지 않습니다.

내 프로젝트 폴더 하나에 이어 쌓고 싶다면(선택) 앞 장까지 따라 한 폴더에 이 폴더를 **숨김 파일(`.gitignore`·`.env.example`·`.python-version`)까지** 덮어씁니다.
- macOS·리눅스: `cp -r ch00/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch00\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. **`Gemini API 키를 찾지 못했습니다.`**: `.env`가 없거나 `GEMINI_API_KEY=` 뒤가 비었습니다. 또는 `.env`가 없는 다른 폴더(상위 폴더 포함)에서 실행했습니다. 해결: 프로젝트 폴더에서 `.env.example`을 `.env`로 복사하고 키를 넣습니다.
2. **`Gemini API 오류 400: API key not valid. Please pass a valid API key.`**: 키를 잘못 붙여 넣었습니다(앞뒤 따옴표·일부만 복사). 해결: AI Studio에서 키를 다시 복사합니다.
3. **`ModuleNotFoundError: No module named 'ragkit'`**: `uv run` 없이 `python -m ragkit.check`를 시스템 파이썬으로 실행했습니다. 해결: 명령 앞에 `uv run`을 붙이거나 VS Code 인터프리터를 `.venv`로 고릅니다.
