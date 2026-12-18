# 6장. 답을 채점하기: 충실도·정답성·거절률, LLM 채점기 보정과 Ragas 맞대기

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
- macOS·리눅스: `cp -r ch06/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch06\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `labs.agreement` → `…-A.csv: 정해진 값이 아닙니다: q04 정답성 '부분', q04 충실도 '모두'`와 허용 값 한 줄 | 라벨 칸에 정해진 말이 아닌 값(부분 정답을 '부분'으로, '모두 뒷받침'을 '모두'로) | 정답성은 `맞음`·`틀림`, 충실도는 `모두 뒷받침`·`일부`·`아님`·`해당 없음`(부분 정답은 틀림) |
| 결과 파일 없이 `labs.ragas_box` → `Ragas가 설치되어 있지 않습니다: uv sync --group ragas` | 기본 설치에는 Ragas가 없습니다(선택 그룹) | `uv sync --locked --group ragas`(끝나면 `uv sync --locked`로 되돌릴 수 있음) |
| 라벨을 매깁니다 `labs.label_sheet`를 다시 돌림 → `이미 라벨이 든 시트가 있어 새로 쓰지 않습니다: …-A.csv` | 시트를 새로 쓰면 매긴 라벨이 지워집니다 | 일치도는 `labs.agreement`로 봅니다. 정말 새로 쓰려면 `--force` |
| GPT 캐시(`cache/ch06-gpt.jsonl`) 없이 `labs.agreement` → `openai가 설치되어 있지 않습니다: uv sync --locked --group gpt` | 기본 설치에는 openai가 없습니다(선택 그룹 `gpt`) | `uv sync --locked --group gpt` |
| 4를 고친 뒤 → `OpenAI API 키를 찾지 못했습니다(6장 두 번째 채점자).`와 할 일 세 줄 | `.env`에 `OPENAI_API_KEY`가 없습니다(Gemini 키만 넣음) | `.env`에 자기 `OPENAI_API_KEY=` 한 줄. 캐시 재생만 할 거면 저장소의 `cache/ch06-gpt.jsonl`을 지우지 않습니다 |
