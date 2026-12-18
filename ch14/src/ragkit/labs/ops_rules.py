"""13장 운영 판정 규칙 '잃지 않고 줄이기'(10일차 결정 4). 결과 전에 정함.

캐시와 공급자 바꾸기는 점수를 올리는 기법이 아니라 돈과 시간을 줄이는
기법이다. 그래서 정답성은 '잃지 않기', 비용·지연은 '늘리지 않기'를
본다. 후보마다 기준선 대비 세 조건(캐시는 넷)을 모두 넘어야 한다.

  ① 정답성 짝 차이(후보 − 기준선, 부트스트랩 1,000번·시드 0)
     구간 위 끝 ≥ 0. 즉 '떨어졌다'고 구분되지 않음
  ② 질문당 비용(실행일 단가, 채점 비용 뺌) ≤ 기준선
  ③ 끝에서 끝까지 p95 지연 ≤ 기준선
  ④ 캐시만: 판만 다른 짝 사이 잘못 적중 0건, 전체 잘못 적중 비율
     (잘못 적중 ÷ 흘린 질의 수) ≤ 1%

넘은 후보 중 질문당 비용이 가장 작은 것을 고른다. 없으면 기준선을
그대로 쓴다. 지연 예산 1초(10장 결정 3)는 판정에 쓰지 않고 넘는지만
보고 줄로 찍는다.

기준선과 비교 단위
  기준선 = 12장 3부 최종 칸(② + 판 필터, 전수, 3,072차원, 답 ③ 구조화
  출력, gemini-3.5-flash-lite), 평가 세트 techdocs-v1 89문항.
  공급자: 같은 89문항 × RUNS바퀴를 실제로 불러 잰 기록끼리 비교한다.
    검색까지는 같고 생성만 바꾼다. 정답성은 judge-v2(Gemini)가 매긴다.
  캐시: 지연 측정 질의 묶음(490개) + 판만 바꾼 짝을 STREAM_SEED 순서로
    흘린다. 비교 기준은 같은 흐름의 '캐시 없음' 칸이다. 정답성 ①은 흐름
    안의 평가 세트 원 질문(89문항)에 실제로 돌려준 답으로 매긴다.

잘못 적중(④)
  적중한 캐시 항목의 원 질의가 다른 문항이거나(질의 묶음 id의 앞부분이
  다름) 질문 속 판(version_of)이 다르면 잘못 적중이다. 판만 다른 것은
  다시 둘로 나눈다. 그 문항의 근거 인용문이 다른 판 문서에도 글자
  그대로 있으면 '인용 판 틀림', 없으면(또는 근거가 없으면) '내용 틀림'.

의미 캐시 임계값(코사인 유사도, 1 = 같음, 이 값 이상이면 적중)
  편집장 기본값 0.95·0.90 그대로. 결과 전에 질의 묶음의 '변형 → 원
  질문' 유사도 분포만 보고 정했다(변형 392개, 중앙값 0.960, 5% 0.923,
  0.95 이상 69%, 0.90 이상 99%). 판만 다른 짝·다른 문항 사이 분포는
  보지 않았다.
"""

from dataclasses import dataclass

RUNS = 3  # 지연: 평가 세트 89문항 × 3바퀴(267표본)
THRESHOLDS = (0.95, 0.90)  # 의미 캐시 임계값 두 칸
STREAM_SEED = 0  # 캐시 실험 질의 순서
VERSION_WRONG_MAX = 0  # ④ 판만 다른 짝 사이 잘못 적중 허용치
WRONG_RATE_MAX = 0.01  # ④ 전체 잘못 적중 비율 허용치
LATENCY_BUDGET_MS = 1000.0  # 보고 줄만(판정에 쓰지 않음)
BASELINE = "기준선"


@dataclass(frozen=True)
class Candidate:
    """판정에 들어가는 후보 한 칸(숫자는 실행 결과에서 채운다)."""

    name: str
    upper: float  # ① 정답성 짝 차이 구간 위 끝
    usd: float  # ② 질문당 비용(실행일 단가)
    p95_ms: float  # ③ 끝에서 끝까지 p95
    base_usd: float  # 같은 질의로 잰 기준선 질문당 비용
    base_p95_ms: float  # 같은 질의로 잰 기준선 p95
    version_wrong: int | None = None  # ④ 캐시만
    wrong_rate: float | None = None  # ④ 캐시만


def checks(c: Candidate) -> dict[str, bool]:
    """조건마다 넘었나. 캐시가 아니면 ④는 없다."""
    result = {
        "①": c.upper >= 0,
        "②": c.usd <= c.base_usd,
        "③": c.p95_ms <= c.base_p95_ms,
    }
    if c.version_wrong is not None:
        result["④"] = (c.version_wrong <= VERSION_WRONG_MAX
                       and c.wrong_rate <= WRONG_RATE_MAX)
    return result


def passes(c: Candidate) -> bool:
    return all(checks(c).values())


def choose(candidates: list[Candidate]) -> str:
    """넘은 후보 중 질문당 비용 최소. 없으면 BASELINE."""
    ok = [c for c in candidates if passes(c)]
    if not ok:
        return BASELINE
    return min(ok, key=lambda c: c.usd).name
