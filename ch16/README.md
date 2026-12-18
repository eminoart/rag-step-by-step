# 16장. 프레임워크로 다시 짜고 보고서 쓰기

실습 장소: 내 PC(uv·VS Code)

책을 따라 하다 막히면 이 폴더의 정답 파일과 내 코드를 비교해 보세요.

## 이 폴더

- `cache/` — 응답 캐시(API 키 없이 같은 결과를 재생할 때 읽음)
- `data/` — 실습 데이터(가상 회사 문서·공개 데이터 사본과 출처)
- `evalsets/` — 평가 세트와 검토 시트
- `notebooks/` — 구글 코랩 노트북
- `reports/` — 개선 보고서 틀과 결과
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
- macOS·리눅스: `cp -r ch16/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch16\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. **`LangChain이 설치되어 있지 않습니다(16장 선택 그룹).`**: `uv sync --locked`(그룹 없이)로 설치했거나, 앞 장 습관대로 그룹 없이 다시 sync해서 선택 그룹이 지워졌습니다. `uv sync --locked --group framework` 뒤 `uv run --group framework …`.
2. **`Gemini API 키를 찾지 못했습니다.`**: 받은 캐시(`cache/ch16-answers.jsonl` 등)를 옮기거나 지운 채 키 없이 돌렸습니다. 캐시를 되돌리거나 `.env`에 `GEMINI_API_KEY`를 넣습니다.
3. **`지연 기록이 없습니다: cache/ch16-latency.jsonl`**: 기록 없이 `ch16_latency`. 키를 넣고 `--fresh`로 먼저 잽니다.
4. (끝 절) **`동결한 평가 세트를 찾지 못했습니다 … 초안만 있습니다`**: 4장 초안만 있고 동결 전에 `own_report`. 시트에 판정을 적고 `freeze_own`부터.
5. (끝 절) **`검토 시트를 반영하지 못했습니다: 판정이 빠졌습니다(19개): c001, …`**: 판정 칸을 비운 채 `freeze_own`. 본 문항마다 유지·고침·버림.
6. (끝 절) **`문서가 평가 세트 my-docs을 만들 때와 다릅니다(문서 해시 불일치).`**: 초안을 만든 뒤 `my-docs/`의 문서를 고쳤습니다. 문서를 되돌리거나 4장 과제를 새 이름(`--name my-docs-2`, 초안 이름에는 '.'을 쓸 수 없음)으로 다시 합니다.
