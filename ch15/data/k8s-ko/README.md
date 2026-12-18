# 쿠버네티스 한국어 문서(3부 실습 데이터)

이 폴더의 `.md` 파일은 쿠버네티스 문서 한국어판의 원문 사본이다.

- 저작자: The Kubernetes Authors
- 원본: https://github.com/kubernetes/website 의 `content/ko/docs` (사이트 https://kubernetes.io/ko/docs/home/)
- 라이선스: Creative Commons Attribution 4.0 International(CC BY 4.0). 전문은 같은 폴더의 `LICENSE`(원본 저장소의 LICENSE 파일 그대로).
- 'Kubernetes' 이름과 로고의 상표 정책은 문서 사이트 바닥글이 가리키는 LF Projects, LLC 정책(https://lfprojects.org/policies/)을 따른다. 이 책과 예제는 쿠버네티스 프로젝트가 만들거나 보증한 것이 아니다.

| 폴더 | 판 | 브랜치 | 커밋 | 커밋 날짜 | 파일 |
|---|---|---|---|---|---|
| `v1.35/` | v1.35 | `release-1.35` | `8817d358864b70a9710c5ad34f78df6a239be33d` | 2026-08-26 | `.md` 537개 |
| `v1.36/` | v1.36 | `release-1.36` | `1de955ebabe7e17da1ebb4f582635491227f4157` | 2026-08-26 | `.md` 545개 |

- 받은 날: 2026-12-15. 받는 법: `uv run python scripts/fetch_k8s_docs.py`(커밋을 고정해 받는다).
- 바꾼 점: `content/ko/docs` 아래 `.md` 파일만 골라 담았다(그림·HTML·다른 언어·`content/ko/includes` 등은 뺐다). 파일 내용은 고치지 않았다.
- 실습 코드(`src/ragkit/hugo.py`)가 읽을 때 앞머리를 떼고 Hugo 숏코드를 사이트가 보여 주는 글에 가깝게 바꾼다(예: `{{< note >}}` → `참고:`). 이 변환은 원문 파일을 바꾸지 않는다.
- 이 사본을 받은 2026-12-15에 문서 사이트의 최신 판은 v1.37(저장소 `main`)이다. 이 책은 판이 고정된 릴리스 브랜치 가운데 가장 새로운 두 판(v1.36·v1.35)을 쓴다.
