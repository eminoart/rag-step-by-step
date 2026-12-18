# 한 단계씩 뜯어보는 RAG

검색 증강 생성을 평가 세트부터 프레임워크 없이 직접 짜고 숫자로 재기

**실습 사이트: https://eminoart.github.io/rag-step-by-step/**

책 「한 단계씩 뜯어보는 RAG」(이민호·이진범 지음, 퍼플)의 예제 저장소입니다. RAG를 프레임워크 없이 한 단계씩 직접 짜고, 평가 세트와 점수표를 먼저 만든 뒤 무엇을 바꾸든 같은 점수표로 잽니다.

## 실습 환경

- uv 0.13.13, Python 3.13(장 폴더의 `.python-version`), 패키지 버전은 장마다 `uv.lock`에 고정했습니다.
- 내 PC(macOS·Windows·Linux)에서 uv와 VS Code로 실습합니다. GPU가 필요한 실습(0장 확인, 9장 리랭커 한 칸, 부록 ①)만 구글 코랩에서 합니다.
- Gemini API 키는 없어도 됩니다. 장 폴더의 `cache/`(응답 캐시)로 책과 같은 점수표를 키 없이 재생합니다(0원). 처음부터 다시 부를 때만 키가 필요하고, 호출 수와 예상 비용은 각 장 첫머리에 있습니다.

## 받는 법

```console
git clone --depth 1 https://github.com/eminoart/rag-step-by-step.git
```

저장소가 커서(약 1GB) 시간이 걸립니다. git이 없으면 GitHub 화면의 **Code > Download ZIP**으로 받습니다.

장 폴더(`ch00`~`ch16`)는 그 장을 끝낸 상태의 프로젝트 전체입니다. 코드·데이터·응답 캐시·`uv.lock`이 다 들어 있어 **그 장 폴더에서 바로 시작하는 것이 기본**입니다. 어느 부부터 읽어도 앞 장 폴더가 필요 없습니다.

```console
cd rag-step-by-step/ch05
uv sync --locked
uv run pytest -q
```

API 키를 쓸 때는 `.env.example`을 `.env`로 복사하고 `=` 뒤에 키를 넣습니다. 다음 장 폴더로 옮길 때 `.env`도 함께 복사합니다(커밋하지 않습니다).

**내 프로젝트 폴더 하나에 이어 쌓고 싶다면(선택)**: 앞 장까지 따라 한 폴더에 다음 장 폴더를 **숨김 파일(`.gitignore`·`.env.example`)까지** 덮어씁니다.

```console
# macOS·리눅스: 끝의 /. 가 숨김 파일까지 복사합니다(cp -r ch05/* . 는 숨김 파일을 빠뜨립니다)
cp -r rag-step-by-step/ch05/. ragkit-book/

# Windows(PowerShell)
Copy-Item rag-step-by-step\ch05\* ragkit-book\ -Recurse -Force
```

탐색기·Finder로 복사할 때는 숨긴 항목을 표시하고 복사합니다(macOS Finder는 `Cmd+Shift+.`). `.gitignore`를 빠뜨리면 12장에서 143MB짜리 `index/`가 커밋 대상이 됩니다. 덮어써도 지워지지 않는 옛 파일은 그 장 첫머리가 알려 줍니다(8장 `src/ragkit/search.py`, 12장 `src/ragkit/index.py`). 덮어쓴 뒤 `uv sync --locked`로 설치합니다.

## 장 목록

| 장 | 제목 | 다루는 기술 |
|---|---|---|
| [0장](ch00/) | 실습 환경: uv·VS Code·코랩 작업대와 Gemini 키, 갈아 끼울 수 있는 LLM 호출 | uv · API 키 관리 · LLM 공급자 추상화 · 응답 캐시 |
| [1장](ch01/) | 앞 권에서 여기까지: LLM 호출·토큰·임베딩을 한 번에 다시 보기 | LLM 호출 · 토큰 · 임베딩 |
| [2장](ch02/) | 문서 없이 물으면 왜 틀리나: 가장 단순한 RAG 기준선 | RAG 파이프라인 · 청킹 · 기준선 |
| [3장](ch03/) | 임베딩과 유사도를 직접: 코사인·정규화·NumPy 전수 검색 | 임베딩 · 코사인 유사도 · 벡터 검색 |
| [4장](ch04/) | 재는 것부터: 평가 세트와 Recall@k·MRR·nDCG 직접 구현 | RAG 평가 · 평가 세트 합성 · Recall@k · MRR · nDCG |
| [5장](ch05/) | 근거 달고 답하기: 인용 표시와 "문서에 없으면 모릅니다" | 근거 기반 생성 · 인용 · 거절 |
| [6장](ch06/) | 답을 채점하기: 충실도·정답성·거절률, LLM 채점기 보정과 Ragas 맞대기 | LLM-as-a-Judge · 충실도 · Ragas |
| [7장](ch07/) | 약관은 표와 조항으로 되어 있다: 파싱·청킹 실험과 새 평가 세트 | 문서 파싱 · 청킹 전략 · 표 처리 |
| [8장](ch08/) | 키워드와 뜻을 섞기: kiwipiepy BM25 직접 구현과 RRF 하이브리드 | BM25 · 형태소 분석 · 하이브리드 검색 · RRF |
| [9장](ch09/) | 다시 고르기: 오픈 cross-encoder 리랭커 | 리랭커 · cross-encoder |
| [10장](ch10/) | 질문을 고쳐 묻고 조각에 문맥 붙이기: 질의 변환과 컨텍스트 검색 | 질의 변환 · HyDE · 멀티쿼리 · Contextual Retrieval |
| [11장](ch11/) | 임베딩 모델 고르기와 미세조정: Gemini 대 bge-m3, 임베딩·리랭커를 우리 문서에 맞추기 | 임베딩 모델 선택 · 미세조정 |
| [부록 ①](ch11/) | [실습] 임베딩·리랭커 미세조정 실습: 11장 결과표를 코랩에서 직접 만들기 | 임베딩 미세조정 · 리랭커 미세조정 · 코랩 GPU |
| [12장](ch12/) | 벡터 인덱스 뜯어보기: IVF·HNSW를 작게 직접 짜고 FAISS·Qdrant로 갈아 끼우기 | 벡터 DB · ANN 인덱스 · IVF · HNSW · FAISS · Qdrant |
| [13장](ch13/) | 운영 직전에 재야 할 것: 관측·비용·지연·캐싱, 그리고 공급자 바꾸기 | LLMOps · 관측 · OpenTelemetry · 의미 캐시 · 비용·지연 |
| [14장](ch14/) | 조문이 조문을 부른다: 법령 참조 그래프로 GraphRAG | GraphRAG · 지식 그래프 · 온톨로지 · 다중 홉 검색 |
| [15장](ch15/) | 검색을 몇 번 할 것인가: 긴 문맥·기본 RAG·에이전틱 RAG 비교 | 에이전틱 RAG · Adaptive RAG(라우터) · 긴 문맥 LLM · 함수 호출 |
| [16장](ch16/) | 프레임워크로 다시 짜고 보고서 쓰기 | LangChain · 숨은 기본값 · RAG 평가 보고서 |

부록 ①은 11장 폴더(`ch11/`)를 그대로 씁니다.

## 코랩 노트북

| 장 | 노트북 | 열기 |
|---|---|---|
| 0장 | `ch00/notebooks/colab_check.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/rag-step-by-step/blob/main/ch00/notebooks/colab_check.ipynb) |
| 9장 | `ch09/notebooks/ch09_reranker_colab.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/rag-step-by-step/blob/main/ch09/notebooks/ch09_reranker_colab.ipynb) |
| 부록 ① | `ch11/notebooks/appendix1_finetune_colab.ipynb` | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eminoart/rag-step-by-step/blob/main/ch11/notebooks/appendix1_finetune_colab.ipynb) |

코랩에서 열면 런타임 유형을 GPU로 바꾸고 위에서부터 차례로 실행합니다. 노트북의 저장소 받기 셀에는 이 저장소 주소가 이미 들어 있습니다. Gemini 키는 코랩 **보안 비밀**에 넣고, 코드나 노트북에 직접 적지 않습니다.

## 장 폴더 구성

- `src/ragkit/` — 직접 짜는 작은 RAG 패키지(장마다 앞 장 코드를 이어받아 늘어남)
- `tests/` — 테스트. 본문이 `uv run pytest`로 돌리라고 할 때 씁니다
- `cache/` — 응답 캐시. 키 없이 책과 같은 결과를 재생할 때 읽습니다
- `data/`·`evalsets/`·`runs/` — 실습 데이터, 평가 세트와 검토 시트, 실행 기록
- `notebooks/` — 구글 코랩 노트북
- `check.sh` — 그 장까지의 명령을 차례로 돌려 확인하는 스크립트(macOS·리눅스, `bash check.sh`)
- `pyproject.toml`·`uv.lock`·`.python-version` — 고정한 의존성과 파이썬 버전
- `README.md` — 이 폴더 설명과 '자주 막히는 곳'

## 바뀐 점

책 1쇄(2026년 12월)와 출력이 달라지는 수정을 하면 여기에 날짜·장·내용을 적습니다.

- 2026-12-18: 책 1쇄와 같은 코드로 처음 올림

## 라이선스

코드는 [MIT 라이선스](LICENSE)입니다. 합성 데이터(가상 회사 문서·평가 세트·캐시)는 CC BY 4.0, 공개 데이터(쿠버네티스 문서 한국어판, 근로기준법·시행령·시행규칙)는 원래 이용 조건을 따릅니다. 자세한 내용은 [DATA-LICENSE.md](DATA-LICENSE.md)에 있습니다.
