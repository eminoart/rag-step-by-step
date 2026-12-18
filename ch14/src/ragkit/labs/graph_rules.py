"""14장 그래프 판정 규칙 '다중 홉은 올리고 단일 홉은 잃지 않기'.

day11 결정 4·5. 결과를 보기 전에 정해 이 파일만 따로 커밋한다. 칸 목록,
시작 청크 수 k, 넓힌 조문을 넣는 상한, 고침 한 가지도 여기서 고정한다.

기준선과 비교 단위
  기준선 = 3부 최종 칸을 법령에 그대로: 뜻 검색(gemini-embedding-2
  3,072차원) 전수, 상위 K개로 답 ③ 구조화 출력(gemini-3.5-flash-lite),
  채점 judge-v2 정답성. 판 필터는 법령에 판이 없어 끈다.
  평가 세트 = 동결한 law-v1(그래프 코드보다 먼저 동결, 결정 3).
  다중 홉·단일 홉 태그로 문항을 나눠 칸마다 같은 문항끼리 짝지어 비교.

후보마다 기준선 대비 세 조건을 모두 넘어야 한다.
  ① 다중 홉 문항 정답성 짝 차이(후보 − 기준선, 부트스트랩 1,000번·
     시드 0) 95% 구간 아래 끝 > 0. 즉 '올랐다'고 구분됨
  ② 단일 홉 문항 정답성 짝 차이 구간 위 끝 ≥ 0. 즉 '떨어졌다'고
     구분되지 않음(12·13장과 같은 모양)
  ③ 질문당 추가 지연(끝에서 끝까지 p95, 후보 − 기준선) ≤ 1초(10장
     지연 예산), 그리고 질문당 비용(law-v1 전체 문항 평균, 실행일 단가,
     채점 뺌) ≤ 기준선의 2배. LLM 개념 추출처럼 색인 때 한 번 드는
     비용은 질문당 비용에 넣지 않고 따로 보고한다(10장과 같은 방식)
검색 지표(근거 조문 전부 회수율: 다중 홉은 근거 조문이 모두 컨텍스트에
들어왔나)와 충실도는 보고만 한다.
넘은 후보 중 질문당 비용이 가장 작은 것을 4부 기본으로 둔다. 없으면
'그래프는 기본에 넣지 않는다'. 다중 홉 약 30·단일 홉 약 20문항뿐이라
구간이 넓어 '넘지 못함'이 나오기 쉽다. 답 없음 문항은 판정에 넣지 않고 보고만 한다.

칸(CELLS). 모두 같은 질의 임베딩·같은 답 모델·같은 채점
  벡터(기준선)       뜻 검색 상위 K개
  하이브리드(참고)   8장 BM25(품사 고르기) + RRF 상위 K개. 보고만
  그래프 1홉         뜻 검색 상위 START_K개 청크(시작) + 그 조문들의
                     이웃 조문(간선 세 종류, 1홉)의 청크를 그래프 차례로
  그래프 2홉         같은 방식으로 2홉까지
  그래프 2홉 + 고침  결정 5의 고침 한 가지(아래)
  LLM 개념 그래프    LLM이 뽑은 개념을 함께 가진 조문(1홉)을 고침과
                     같은 방식(질문 유사도로 다시 골라 상한 안)으로
  '그래프 차례': 시작 청크 순위대로, 한 조문의 이웃은 간선 종류
  (EDGE_KINDS 차례) → 조문 차례(법 → 영 → 규칙, 조 번호 순), 1홉을
  다 넣고 2홉. 넓힌 조문은 청크를 모두 넣되 NAIVE_MAX개에서 멈춘다
  (비용이 끝없이 늘지 않게 하는 안전 상한. 고치기 전 칸의 컨텍스트는
  기준선보다 길다 — 그것이 재려는 실패다).

고침 한 가지(결정 5, 결과 전에 하나만)
  참조·위임 간선만 따라간다(준용은 따라가지 않음). 넓힌 조문의 청크는
  질문 임베딩과의 코사인 유사도로 다시 골라 EXPAND_CAP개만 넣는다.
  그래서 컨텍스트는 START_K + EXPAND_CAP = K개로 기준선과 같은 길이다.
  이 고침으로도 넘지 못하면 결과대로 쓰고 남은 다중 홉은 15장으로 넘긴다.

간선(규칙 그래프, 정규식): 방향은 '인용하는 조문 → 인용된 조문'으로
저장하고, 넓힐 때는 양방향 이웃을 본다(위임은 시행령 쪽이 '법 제N조'로
법을 가리키는 경우가 많아서).
  참조  '제N조(제M항)에 따른'처럼 다른 조문을 가리킴('법 제N조'·'영
        제N조' 포함)
  위임  하위 법령 조문이 가리킨 상위 법령 조문에 '대통령령으로'·
        '고용노동부령으로'가 있을 때(참조 대신 이 종류로)
  준용  가리키는 문장이 '준용한다'로 끝날 때
"""

from dataclasses import dataclass

BASELINE = "벡터"
REFERENCE = "하이브리드"  # 보고만, 채택 후보 아님
K = 5  # 기준선·하이브리드가 답에 넣는 청크 수(앞 부와 같음)
START_K = 3  # 그래프 칸: 뜻 검색으로 찾는 시작 청크 수
EXPAND_CAP = 2  # 다시 고르는 칸: 넓힌 조문에서 넣는 청크 수
NAIVE_MAX = 15  # 고치기 전 칸: 넓힌 조문 청크 안전 상한
EDGE_KINDS = ("참조", "위임", "준용")
FIX_EDGES = ("참조", "위임")  # 고침: 이 간선만 따라간다
CONCEPT = "개념"  # LLM 개념 그래프의 간선(같은 개념을 가진 조문끼리)
N_RESAMPLES = 1000
SEED = 0
LATENCY_ADD_MAX_MS = 1000.0  # ③ p95 추가 지연 상한
COST_RATIO_MAX = 2.0  # ③ 질문당 비용 ≤ 기준선 × 이 값
RUNS = 1  # 지연: law-v1 문항마다 한 번씩 실제로 불러 잰다
NO_GRAPH = "그래프는 기본에 넣지 않는다"


@dataclass(frozen=True)
class Cell:
    """실험 칸 하나. hops가 0이면 그래프를 쓰지 않는 칸."""

    name: str
    hops: int = 0
    edges: tuple[str, ...] = ()
    rerank: bool = False  # 넓힌 조문을 질문 유사도로 다시 골라 상한 안


CELLS = (
    Cell(BASELINE),
    Cell(REFERENCE),
    Cell("그래프 1홉", 1, EDGE_KINDS),
    Cell("그래프 2홉", 2, EDGE_KINDS),
    Cell("그래프 2홉 + 고침", 2, FIX_EDGES, rerank=True),
    Cell("LLM 개념 그래프", 1, (CONCEPT,), rerank=True),
)
CANDIDATES = tuple(c.name for c in CELLS
                   if c.name not in (BASELINE, REFERENCE))


@dataclass(frozen=True)
class Candidate:
    """판정에 들어가는 후보 한 칸(숫자는 실행 결과에서 채운다)."""

    name: str
    multi_low: float  # ① 다중 홉 정답성 짝 차이 구간 아래 끝
    single_high: float  # ② 단일 홉 정답성 짝 차이 구간 위 끝
    p95_ms: float  # 끝에서 끝까지 p95
    usd: float  # 질문당 비용(실행일 단가, 채점 뺌)
    base_p95_ms: float
    base_usd: float


def checks(c: Candidate) -> dict[str, bool]:
    """조건마다 넘었나."""
    return {
        "①": c.multi_low > 0,
        "②": c.single_high >= 0,
        "③": (c.p95_ms - c.base_p95_ms <= LATENCY_ADD_MAX_MS
              and c.usd <= c.base_usd * COST_RATIO_MAX),
    }


def passes(c: Candidate) -> bool:
    return all(checks(c).values())


def choose(candidates: list[Candidate]) -> str:
    """넘은 후보 중 질문당 비용 최소. 없으면 NO_GRAPH."""
    ok = [c for c in candidates if c.name in CANDIDATES and passes(c)]
    if not ok:
        return NO_GRAPH
    return min(ok, key=lambda c: c.usd).name
