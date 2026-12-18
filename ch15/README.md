# 15장. 검색을 몇 번 할 것인가: 긴 문맥·기본 RAG·에이전틱 RAG 비교

실습 장소: 내 PC(uv·VS Code)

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

1. 앞 장까지 따라 한 프로젝트 폴더에 이 폴더를 **숨김 파일(`.gitignore`·`.env.example`·`.python-version`)까지** 덮어씁니다. 0장은 `uv init`으로 만든 `ragkit-book/` 폴더에 덮어씁니다. 받은 폴더에서 바로 실습해도 됩니다.
   - macOS·리눅스: `cp -r ch15/. 내-프로젝트/`
   - Windows(PowerShell): `Copy-Item ch15\* 내-프로젝트\ -Recurse -Force`
2. 프로젝트 폴더에서 `uv sync --locked`로 설치합니다.
3. 본문의 `uv run …` 명령을 차례로 실행합니다. API 키가 없어도 `cache/`의 응답 캐시로 책과 같은 결과를 재생합니다(0원).

키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. `.env`는 커밋하지 않습니다.

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. **`지연 기록이 모자랍니다: cache/ch15-latency.jsonl (긴 문맥 0줄, 필요 231줄)`**: 기록 파일이 없거나 `--fresh`를 1~3바퀴 다 돌리지 않았습니다. 키를 넣고 `ch15_runs --fresh --run 1`~`3`(이미 잰 문항은 건너뜀)
2. **`라우터 지연 기록이 모자랍니다: cache/ch15-router-latency.jsonl`**: `ch15_router --fresh`를 먼저
3. **`Gemini API 키를 찾지 못했습니다.`**: 기록을 옮겨 둔 뒤 키 없이 `--fresh`를 돌렸습니다. `.env`에 `GEMINI_API_KEY`를 넣습니다. 이때 남는 '오류' 트레이스 한 줄은 세지 않으므로 키를 넣고 같은 명령을 다시 돌리면 됩니다. 받은 기록을 그대로 둔 채 `--fresh`를 치면 이 오류 대신 `[측정] 1바퀴 0줄`과 `[건너뜀]` 안내가 나옵니다(잴 문항이 없어 키를 찾지 않음).
4. **`Gemini API 오류 402: Your prepayment credits are depleted`**: 계정 선불 크레딧이 바닥났습니다. 채운 뒤 같은 명령을 다시 돌리면 캐시에 있는 답·채점은 다시 부르지 않습니다
