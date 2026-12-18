# 12장. 벡터 인덱스 뜯어보기: IVF·HNSW를 작게 직접 짜고 FAISS·Qdrant로 갈아 끼우기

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
- macOS·리눅스: `cp -r ch12/. 내-프로젝트/`
- Windows(PowerShell): `Copy-Item ch12\* 내-프로젝트\ -Recurse -Force`

## 자주 막히는 곳

오류는 맨 아래 줄부터 읽습니다. 여기에 없으면 책 본문 그 장 끝의 '자주 막히는 곳'도 함께 보세요.

1. **프로젝트 폴더 밖에서 실행**: `문서 폴더가 없습니다: data/k8s-ko`. 원인: 상대 경로로 문서를 찾습니다. 해결: `pyproject.toml`이 있는 폴더에서 실행.
2. **규모 기록 없이 판정**: `규모 기록이 없습니다. 먼저 uv run python -m ragkit.labs.scale --fresh`. 원인: `cache/ch12-scale.json`을 지웠거나 옮기지 않음. 해결: 저장소의 기록을 되살리거나 `scale --fresh`(4코어로 약 7분, 메모리 16GB 이상 권장).
3. **옛 글의 Qdrant `client.search(...)`**: `AttributeError: 'QdrantClient' object has no attribute 'search'`. 원인: qdrant-client 1.20에서는 `search`가 없습니다. 해결: `client.query_points(collection, query=…, limit=…, query_filter=…).points`.
4. (참고) 판정이 빈 검토 시트로 동결: 빈 판정 id 목록을 보여 주고 멈춥니다.
5. **11장 폴더에 덮어쓰고 옛 `src/ragkit/index.py`가 남음**: 실행·테스트는 통과하지만 `[주의] 11장의 src/ragkit/index.py가 남아 있습니다 …`가 표준 오류로 나옵니다. 원인: 12장에서 이 파일을 `src/ragkit/index/` 패키지로 옮겼고 덮어쓰기는 옛 파일을 지우지 않습니다(같은 이름이면 패키지가 먼저 잡혀 옛 파일은 쓰이지 않음). 해결: macOS·리눅스 `rm src/ragkit/index.py`, Windows `del src\ragkit\index.py`.
