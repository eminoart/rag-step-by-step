# 7장. 약관은 표와 조항으로 되어 있다: 파싱·청킹 실험과 새 평가 세트

실습 장소: 내 PC(uv·VS Code)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `_steps/` — 본문 단계마다의 중간 상태(본문이 이 파일을 가리킬 때 씀)
- `cache/` — 응답 캐시(API 키 없이 같은 결과를 재생할 때 읽음)
- `data/` — 실습 데이터(가상 회사 문서·공개 데이터 사본과 출처)
- `evalsets/` — 평가 세트와 검토 시트
- `notebooks/` — 구글 코랩 노트북
- `runs/` — 실행 기록(점수표를 다시 볼 때 읽음)
- `scripts/` — 데이터를 받거나 만드는 스크립트
- `src/` — ragkit 패키지(이 장까지 만든 코드)
- `tests/` — 테스트(`uv run pytest`)
- `check.sh` — 이 장 명령을 차례로 돌려 확인하는 스크립트(macOS·리눅스, `bash check.sh`)
- `pyproject.toml` — 프로젝트 설정과 의존성
- `uv.lock` — 고정한 패키지 버전(`uv sync --locked`가 읽음)

## 쓰는 법

1. 앞 장까지 따라 한 프로젝트 폴더에 이 폴더를 **숨김 파일(`.gitignore`·`.env.example`·`.python-version`)까지** 덮어씁니다. 0장은 `uv init`으로 만든 `ragkit-book/` 폴더에 덮어씁니다. 받은 폴더에서 바로 실습해도 됩니다.
   - macOS·리눅스: `cp -r ch07/. 내-프로젝트/`
   - Windows(PowerShell): `Copy-Item ch07\* 내-프로젝트\ -Recurse -Force`
2. 프로젝트 폴더에서 `uv sync --locked`로 설치합니다.
3. 본문의 `uv run …` 명령을 차례로 실행합니다. API 키가 없어도 `cache/`의 응답 캐시로 책과 같은 결과를 재생합니다(0원).

키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. `.env`는 커밋하지 않습니다.

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. `ModuleNotFoundError: No module named 'pdfplumber'`. 6장 가상 환경 그대로 실행. `uv sync --locked`.
2. `문서가 평가 세트 fintech-v1을 만들 때와 다릅니다(파일 해시 불일치)`. 문서 앞머리 한 줄만 바꿔도 멈춥니다(7장 `files_hash`는 파일 바이트 전체). 되돌리거나 새 이름으로 다시 만듭니다.
3. `판정이 빠졌거나 틀렸습니다: f005, …`. 검토 시트 판정 칸이 비었는데 동결. 유지·고침·버림을 적습니다.
