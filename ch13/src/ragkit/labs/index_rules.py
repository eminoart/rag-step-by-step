"""12장 인덱스 판정 규칙 '잃지 않기'(9일차 결정 3). 결과 전에 정함.

인덱스는 점수를 올리는 기법이 아니라, 전수 검색을 흉내 내며 조금
잃는 대신 빨라지거나 작아지는 기법이다. 그래서 '이기기'가 아니라
'잃지 않기'를 본다. 후보마다 세 조건을 모두 넘어야 한다.

  ① 목표 규모에서 검색 단계 p95 ≤ 50ms(이 환경 CPU 4코어, 스레드 기본)
  ② 전수 대비 ANN 재현율@10 ≥ 0.95(지연 측정 질의 묶음 평균)
  ③ 평가 세트 Hit@1·MRR@10의 짝지은 차이(후보 − 전수, 부트스트랩
     1,000번·시드 0) 구간 위 끝 ≥ 0. 즉 '떨어졌다'고 구분되지 않음

셋을 넘은 후보 중 메모리가 가장 작은 것을 고른다. 넘은 후보가 없거나
전수 검색이 ①을 넘으면(전수로도 충분히 빠르면) 전수를 그대로 쓴다.

규모 두 겹(결정 2): ②·③은 실제 문서 전부로 잰다. ①과 메모리는 실제
규모와, 실제 임베딩을 복제해 잡음을 더한 벡터(SIZES)에서 잰다. 늘린
벡터의 재현율은 실제 분포가 아니라서 재지도 쓰지도 않는다. 그래서
목표 규모 판정의 ②·③은 실제 문서에서 같은 매개변수로 잰 값이다.
판정은 두 번 낸다: 지금 규모(실제 문서 전부)와 목표 규모(TARGET).
ANN 재현율@10의 '겹침'은 같은 점수(동점)도 같은 것으로 센다(두 판에
글이 같은 청크는 벡터도 같다. ann-benchmarks와 같은 방식).
"""

from dataclasses import dataclass

P95_LIMIT_MS = 50.0  # ① 지연 목표(이 책의 기준, 검색 단계만)
RECALL_MIN = 0.95  # ② ANN 재현율@10 하한
RECALL_K = 10
METRICS = ("hit@1", "mrr@10")  # ③ 짝지은 차이를 볼 평가 세트 지표
FLAT = "전수"
DIM = 768  # 인덱스 실험 차원(3,072의 앞 768개, 3장 방식)
SIZES = (100_000, 300_000, 1_000_000)  # 늘린 규모
TARGET = 1_000_000  # 목표 규모: 지금 문서가 약 80배로 늘었을 때
NOISE = 0.25  # 복제 벡터에 더하는 잡음의 길이(원래 길이 1)
TIE = 1e-6  # 이만큼 안의 점수 차이는 동점으로 본다


@dataclass(frozen=True)
class Candidate:
    """판정에 들어가는 후보 한 칸(숫자는 실행 결과에서 채운다)."""

    name: str
    p95_ms: float  # ① 목표 규모에서 잰 검색 p95
    recall: float  # ② 실제 문서에서 잰 ANN 재현율@10
    upper: dict[str, float]  # ③ 지표별 짝지은 차이 구간 위 끝
    nbytes: int  # 목표 규모의 인덱스 메모리


def checks(c: Candidate) -> tuple[bool, bool, bool]:
    """세 조건 각각을 넘었나."""
    fast = c.p95_ms <= P95_LIMIT_MS
    close = c.recall >= RECALL_MIN
    kept = all(c.upper[m] >= 0 for m in METRICS)
    return fast, close, kept


def passes(c: Candidate) -> bool:
    return all(checks(c))


def choose(flat_p95_ms: float, candidates: list[Candidate]) -> str:
    """고른 후보 이름. 전수가 ①을 넘거나 넘은 후보가 없으면 FLAT."""
    if flat_p95_ms <= P95_LIMIT_MS:
        return FLAT
    ok = [c for c in candidates if passes(c)]
    if not ok:
        return FLAT
    return min(ok, key=lambda c: c.nbytes).name
