# 13장. 운영 직전에 재야 할 것: 관측·비용·지연·캐싱, 그리고 공급자 바꾸기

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

1. 이 폴더에서 바로 시작합니다. 코드·데이터·응답 캐시·`uv.lock`이 다 들어 있어 앞 장 폴더가 필요 없습니다.
2. 이 폴더에서 `uv sync --locked`로 설치합니다.
3. 본문의 `uv run …` 명령을 차례로 실행합니다. API 키가 없어도 `cache/`의 응답 캐시로 책과 같은 결과를 재생합니다(0원).

키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. `.env`는 커밋하지 않습니다.

내 프로젝트 폴더 하나에 이어 쌓고 싶다면(선택) 앞 장까지 따라 한 폴더에 이 폴더를 **숨김 파일(`.gitignore`·`.env.example`·`.python-version`)까지** 덮어씁니다.
- macOS·리눅스: `cp -r ch13/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch13\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. **`Ollama(http://127.0.0.1:11434)를 부르지 못했습니다: <urlopen error [Errno 111] Connection refused>`**: `ollama serve`가 떠 있지 않습니다. 다른 터미널에서 `ollama serve`를 띄우고 `ollama pull qwen3.5:2b`. 실패하면 기록 파일은 그대로입니다(`.partial`도 남지 않음)
2. **`openai가 설치되어 있지 않습니다: uv sync --locked --group gpt`**: 5절 OpenAI를 다시 잴 때만 필요한 의존성 묶음입니다. 끝나면 `uv sync --locked`로 돌아와도 됩니다(재생에는 필요 없음)
3. **`기록이 없습니다: cache/ch13-latency-ollama.jsonl`**: 기록 파일을 지웠거나 옮기지 않았습니다. 책 저장소의 기록을 복사하거나, 키를 넣고 `--provider ollama --fresh`로 직접 잽니다
4. **`원문을 찾지 못했습니다(해시만 있음)`**: 평가 세트·질의 묶음에 없는 새 질문을 `traced`로 남긴 줄을 `replay`했습니다. 원문을 남기지 않는 것이 기본이라 정상 동작입니다. 다시 돌려야 하는 질문이면 `--keep-text`로 남기거나 원문을 따로 보관합니다
