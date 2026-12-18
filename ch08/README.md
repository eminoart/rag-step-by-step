# 8장. 키워드와 뜻을 섞기: kiwipiepy BM25 직접 구현과 RRF 하이브리드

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

1. 이 폴더에서 바로 시작합니다. 코드·데이터·응답 캐시·`uv.lock`이 다 들어 있어 앞 장 폴더가 필요 없습니다.
2. 이 폴더에서 `uv sync --locked`로 설치합니다.
3. 본문의 `uv run …` 명령을 차례로 실행합니다. API 키가 없어도 `cache/`의 응답 캐시로 책과 같은 결과를 재생합니다(0원).

키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. `.env`는 커밋하지 않습니다.

내 프로젝트 폴더 하나에 이어 쌓고 싶다면(선택) 앞 장까지 따라 한 폴더에 이 폴더를 **숨김 파일(`.gitignore`·`.env.example`·`.python-version`)까지** 덮어씁니다.
- macOS·리눅스: `cp -r ch08/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch08\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. `ModuleNotFoundError: No module named 'kiwipiepy'`. 7장 가상 환경 그대로 실행(`uv run --no-sync`). `uv sync --locked`.
2. `ValueError: 사용자 사전 data/fintech-user-dict.txt의 형식이 틀렸습니다. 형태와 품사 사이는 탭 한 칸입니다.` + `[loadUserDictionary] Wrong dictionary format at line 5 : 정기예금 플러스 NNP`. 편집기가 탭을 띄어쓰기로 바꿔 저장. 띄어 쓴 상품 이름이 있어 탭으로만 나눕니다.
3. (오류가 아니라 경고) `warning: kiwipiepy==0.25.0 is yanked (reason: "critical bug")`. 버전을 직접 고르다 회수된 0.25.0을 넣으면 **설치는 그대로 성공**(종료 코드 0)하고 경고 한 줄만 나옵니다. 0.25.1로 둡니다.
