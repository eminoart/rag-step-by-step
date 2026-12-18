# 11장. 임베딩 모델 고르기와 미세조정: Gemini 대 bge-m3, 임베딩·리랭커를 우리 문서에 맞추기

실습 장소: 내 PC(uv) + 구글 코랩(부록 ① 미세조정 실습)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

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
- macOS·리눅스: `cp -r ch11/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch11\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

| 증상 | 원인 | 해결 |
|---|---|---|
| `학습용 패키지가 설치되어 있지 않습니다.` | 기본 설치(`uv sync --locked`)로 학습 명령을 돌림 | `uv sync --locked --group finetune` |
| 3·9장처럼 `--group open`만 깔았는데 같은 안내 | `open` 그룹에는 sentence-transformers·torch만 있고 학습기가 쓰는 datasets·accelerate가 없습니다 | `--group finetune`(open을 포함) |
| `임베딩 모델을 불러오지 못했습니다: We couldn't connect to 'https://huggingface.co'…` | 회사망 등에서 모델을 내려받지 못함 | 학습은 코랩에서, 표는 저장소 캐시로 `embed_compare`·`finetune_report` 재생 |
