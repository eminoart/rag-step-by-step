# 5장. 근거 달고 답하기: 인용 표시와 "문서에 없으면 모릅니다"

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
- macOS·리눅스: `cp -r ch05/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch05\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `cite.py: error: argument --prompt: invalid choice: 'json_first' (choose from 'instruct', 'example', 'json', 'json-first')` | 안 이름의 하이픈을 밑줄로 씀 | `--prompt json-first` |
| 키 없이 `labs.cite "사내 식당 메뉴는 어디서 봐요?"` → `Gemini API 키를 찾지 못했습니다.`와 `.env` 안내 세 줄 | 평가 세트에 없는 질문이라 질문 임베딩·답이 캐시에 없습니다 | 평가 세트 질문으로 해 보거나 `.env`에 키를 넣습니다(새 답은 `cache/ch05-answers.jsonl`에 쌓임) |
| 홈 폴더에서 `uv run --project ragkit-book python -m ragkit.labs.prompts` → `평가 세트를 찾지 못했습니다: evalsets/policy-v1.jsonl` | 경로가 지금 폴더 기준입니다(4장 오류 1과 같음) | 프로젝트 폴더로 옮겨 가서 실행 |
