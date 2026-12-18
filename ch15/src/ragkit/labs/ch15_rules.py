"""15장 판정 규칙 '검색을 몇 번 할 것인가'(12일차 결정 1~7).

결과를 보기 전에 정해 이 파일만 따로 커밋한다. 칸 목록, 에이전트 멈춤
조건과 도구, 긴 문맥 입력 순서, 위치 실험, 예산도 여기서 고정한다.

기준선과 비교 단위
  기준선 = 14장 기준선(벡터) 칸 그대로: 뜻 검색(gemini-embedding-2
  3,072차원) 전수, 상위 K개로 답 ③ 구조화 출력(gemini-3.5-flash-lite),
  채점 judge-v2 정답성. 이 장에서는 '기본 RAG'라 부르고 다시 부르지
  않는다(14장 답·채점·지연 기록을 재생, 0원).
  평가 세트 = 동결한 law-v1(77문항, 다중 홉 28·단일 홉 40·답 없음 9,
  커밋 a178bffb). 새 문항을 만들지 않는다.
  다중 홉·단일 홉 태그로 문항을 나눠 칸마다 같은 문항끼리 짝지어 비교.

후보마다 기준선 대비 세 조건을 모두 넘어야 한다. ①②③은 14장
graph_rules와 같다(결정 3, 한 글자도 바꾸지 않음 — 함수도 그대로 씀).
  ① 다중 홉 문항 정답성 짝 차이(후보 − 기준선, 부트스트랩 1,000번·
     시드 0) 95% 구간 아래 끝 > 0. 즉 '올랐다'고 구분됨
  ② 단일 홉 문항 정답성 짝 차이 구간 위 끝 ≥ 0. 즉 '떨어졌다'고
     구분되지 않음(12·13장과 같은 모양)
  ③ 질문당 추가 지연(끝에서 끝까지 p95, 후보 − 기준선) ≤ 1초(10장
     지연 예산), 그리고 질문당 비용(law-v1 전체 문항 평균, 실행일 단가,
     채점 뺌) ≤ 기준선의 2배. LLM 개념 추출처럼 색인 때 한 번 드는
     비용은 질문당 비용에 넣지 않고 따로 보고한다(10장과 같은 방식)
①②를 넘고 ③에서만 떨어진 칸은 '점수는 넘음, 비용으로 기본에 넣지
않음'으로 따로 표시한다(9·11장 방식, 결정 3). 이 칸은 넘은 칸이
아니다.
넘은 후보 중 질문당 비용이 가장 작은 것을 4부 기본으로 둔다. 없으면
'4부 기본은 기본 RAG 그대로'. 답 없음 문항은 판정에 넣지 않고 보고만
한다(거절률). 검색 지표(근거 조문 전부 회수)와 충실도도 보고만 한다.
  근거 전부 회수: 긴 문맥은 1.0(법령 전문이 다 들어감). 에이전트는
  '본 조문'(검색 결과로 받은 조각의 조문 + get_article로 연 조문)이
  근거 조문을 모두 덮었나. law_neighbors가 돌려준 id 목록은 본 것이
  아니다.

칸(CELLS). 모든 칸이 같은 답 모델·같은 답 형식·같은 채점
  긴 문맥          법령 전문(조문 223개)을 한 번에 넣고 답(검색 0번)
  기본 RAG(기준선) 14장 벡터 칸 재생(검색 1번)
  그래프 1홉       14장 그래프 1홉 칸 재생. 후보가 아니다. 판정은 14장
                   결과(×○○ 못 넘음)를 옮겨 적기만
  에이전트         모델이 search_law·get_article을 골라 부르며 반복
  에이전트 + 그래프 위 두 도구 + law_neighbors(14장 규칙 그래프)
  답 형식은 ③ 구조화 출력(인용·거절) 그대로, 인용은 조문 id.
  생성 설정(온도 등)은 앞 장 칸과 같게 두고 바꾸지 않는다.

긴 문맥 입력
  조문 223개를 법 → 영 → 규칙, 조 번호·가지 번호 순(graph.article_key)
  으로 이어 붙이고 조문마다 id 머리를 단다. 청크 235개가 아니라 조문
  단위다. 프롬프트 순서는 법령 전문 → 지시 → 질문(바뀌는 질문을 끝에).
  명시적 캐시 API는 쓰지 않는다. 이 모델의 암묵 캐시 할인율은 공식
  문서로 확인되지 않았다(research/ch15 A7, 가격표 캐시 단가로 한 추정
  뿐). 그래서 판정 ③의 질문당 비용은 모든 입력 토큰을 정가로 셈한
  값(COST_BASIS)이다. 응답 사용량의 cached_content_token_count에 찍힌
  토큰을 캐시 단가 CACHE_INPUT_USD로 셈한 값은 보고만 한다.

에이전트(직접 루프, 자동 함수 호출 끔. 프레임워크 쓰지 않음)
  모델 호출 → 함수 호출 요청 → 우리 코드가 도구 실행 → 결과를 대화에
  붙임 → 멈춤 판단 → 다시 모델 호출. 모델이 도구를 부르지 않고 답하면
  그 답으로 끝낸다(답함).
  도구
    search_law(query)  기준선 검색 그대로(뜻 검색 상위 K개, 조각 글과
                       조문 id)
    get_article(id)    조문 전문
    law_neighbors(id)  '에이전트 + 그래프' 칸에만. 14장 규칙 그래프에서
                       참조·위임 간선으로 이어진 이웃(양방향)의 id·종류
  멈춤 조건(stop_reason). 하나라도 닿으면 도구를 끄고 모은 근거로
  마지막 답(거절 포함)을 한 번 강제한다.
    도구 호출 MAX_TOOL_CALLS번(한 응답의 병렬 호출도 하나씩 센다.
      상한을 넘는 호출은 실행하지 않고 '상한이라 실행하지 않음'을
      관찰로 돌려준다)
    모델 호출 MAX_MODEL_CALLS번(마지막 강제 답 포함). 그래서 루프 안
      모델 호출은 MAX_MODEL_CALLS − 1번까지
    누적 입력 MAX_INPUT_TOKENS토큰(모델 호출마다 받은 입력 토큰 합)
    같은 검색어 되풀이(normalize_query 뒤 같은 것): 첫 되풀이는
      검색하지 않고 관찰에 REPEAT_WARNING을 돌려준다(도구 호출로 셈).
      경고 뒤 다시 되풀이하면 멈춘다
  실행 기록(도구 호출 순서·멈춤 까닭)은 _output/에 남겨 실패 사례에만
  쓴다. 채점은 경로가 아니라 최종 답과 인용으로 judge-v2.

지연·비용(결정 6)
  긴 문맥·에이전트 두 칸은 문항마다 RUNS번 불러 잰다. 채점은 첫 바퀴
  답(SCORED_RUN), p95와 질문당 비용은 모든 바퀴 표본으로 셈한다.
  기준선·그래프 1홉은 14장 기록(RUNS 1)이라 바퀴 수가 다르다(본문 한 줄
  단서). 질문당 비용에는 모델 호출·검색어 임베딩이 들고 채점은 뺀다.

위치 실험(결정 4, 판정에 넣지 않고 보고만)
  답 있는 단일 홉 POSITION_ITEMS문항. 문항마다 근거 조문 하나를 긴 문맥
  묶음의 맨 앞·정가운데·맨 끝(POSITIONS)으로 옮기고 나머지는 원래
  순서(place). 정답성만 채점, 바퀴 1번. 다중 홉은 근거가 둘 이상이라
  위치를 하나로 못 정해 뺀다. 효과가 없으면 결과대로 쓴다.

14장이 넘긴 다섯 문항(HANDOFF): 칸별 맞음/틀림 한 표. 보고만.

예산(결정 6): API 상한 BUDGET_USD(실행일 단가, 채점 포함). 위치 실험을
돌리기 전에 '쓴 돈 + 남은 추정 + 위치 실험 추정'이 상한을 넘을 것 같으면 위치
실험을 POSITION_ITEMS_SMALL문항으로 줄인다(seeded_subset). 그래도 넘을
것 같으면 더 줄이지 않고 멈춰 작가에게 알린다.
"""

import random
import re
import unicodedata
from dataclasses import dataclass

from ragkit.labs import graph_rules as ch14
from ragkit.labs.graph_rules import (  # ①②③을 14장과 같게(결정 3)
    COST_RATIO_MAX, LATENCY_ADD_MAX_MS, N_RESAMPLES, SEED, Candidate,
    checks, passes,
)

__all__ = [
    "COST_RATIO_MAX", "LATENCY_ADD_MAX_MS", "N_RESAMPLES", "SEED",
    "Candidate", "checks", "passes",
]

EVALSET = "law-v1"
MODEL = "gemini-3.5-flash-lite"  # 모든 칸 같은 답 모델
K = ch14.K  # 기준선·search_law가 돌려주는 조각 수(5)

LONG = "긴 문맥"
BASELINE = "기본 RAG"
GRAPH = "그래프 1홉"
AGENT = "에이전트"
AGENT_GRAPH = "에이전트 + 그래프"
KEEP_BASELINE = "4부 기본은 기본 RAG 그대로"

SEARCH = "search_law"
ARTICLE = "get_article"
NEIGHBORS = "law_neighbors"
NEIGHBOR_EDGES = ch14.FIX_EDGES  # 참조·위임(준용은 따라가지 않음)


@dataclass(frozen=True)
class Cell:
    """비교 칸 하나. replay가 있으면 14장 기록을 재생한다."""

    name: str
    searches: str  # 검색 횟수: "0번" / "1번" / "여러 번"
    replay: str | None = None  # 14장 칸 이름
    tools: tuple[str, ...] = ()


CELLS = (
    Cell(LONG, "0번"),
    Cell(BASELINE, "1번", replay=ch14.BASELINE),
    Cell(GRAPH, "1번", replay="그래프 1홉"),
    Cell(AGENT, "여러 번", tools=(SEARCH, ARTICLE)),
    Cell(AGENT_GRAPH, "여러 번", tools=(SEARCH, ARTICLE, NEIGHBORS)),
)
CANDIDATES = (LONG, AGENT, AGENT_GRAPH)
NEW_CELLS = CANDIDATES  # 이 장에서 새로 부르는 칸(나머지는 재생)
CH14_GRAPH_CHECKS = {"①": False, "②": True, "③": True}  # 옮겨 적기만

# 긴 문맥 입력
LEVEL_ORDER = ("법", "영", "규칙")
PROMPT_ORDER = ("법령 전문", "지시", "질문")

# 에이전트 멈춤 조건
MAX_TOOL_CALLS = 6
MAX_MODEL_CALLS = 7  # 마지막 강제 답 포함
MAX_INPUT_TOKENS = 30_000  # 모델 호출마다 받은 입력 토큰의 합
REPEAT_WARNING = ("같은 검색어를 이미 썼습니다. 다른 검색어나 "
                  "get_article을 쓰거나, 모은 근거로 답하세요. "
                  "한 번 더 되풀이하면 여기서 멈춥니다.")
ANSWERED = "답함"
TOOL_LIMIT = "도구 호출 상한"
MODEL_LIMIT = "모델 호출 상한"
TOKEN_LIMIT = "누적 입력 상한"
REPEATED = "같은 검색어 되풀이"

# 지연·채점
RUNS = 3  # 긴 문맥·에이전트: 문항마다 3번(결정 6)
SCORED_RUN = 0  # 채점하는 바퀴(첫 바퀴)
CH14_RUNS = ch14.RUNS  # 재생 칸(기본 RAG·그래프 1홉)은 1번

# 위치 실험(보고만)
POSITION_ITEMS = 40  # 답 있는 단일 홉 전부
POSITION_ITEMS_SMALL = 20  # 예산이 모자랄 때
POSITIONS = ("맨 앞", "가운데", "맨 끝")
POSITION_RUNS = 1

# 14장이 넘긴 다섯 문항(보고만)
HANDOFF = ("l061", "l062", "l008", "l027", "a015")

BUDGET_USD = 10.0  # 15장 API 상한(채점 포함, 실행일 단가)

# 판정 ③ 비용: 정가(캐시 할인율 미확인, 편집장 기본값)
COST_BASIS = "정가"
INPUT_USD = 0.30  # 100만 토큰당, gemini-3.5-flash-lite 입력 정가
CACHE_INPUT_USD = 0.03  # 가격표 캐시 단가. 보고만


# ---- 판정

def label(c: Candidate) -> str:
    """판정 칸에 찍는 말. ①②만 넘고 ③에서 떨어지면 따로 표시."""
    if c.name not in CANDIDATES:
        return "보고만"
    result = checks(c)
    if all(result.values()):
        return "넘음"
    if result["①"] and result["②"]:
        return "점수는 넘음, 비용으로 기본에 넣지 않음"
    return "못 넘음"


def choose(candidates: list[Candidate]) -> str:
    """넘은 후보 중 질문당 비용 최소. 없으면 KEEP_BASELINE."""
    ok = [c for c in candidates if c.name in CANDIDATES and passes(c)]
    if not ok:
        return KEEP_BASELINE
    return min(ok, key=lambda c: c.usd).name


def input_usd(tokens: int, cached: int, basis: str = COST_BASIS
              ) -> float:
    """입력 토큰 비용. 판정은 정가, "캐시"는 보고용."""
    if basis == COST_BASIS:
        return tokens * INPUT_USD / 1e6
    fresh = tokens - cached
    return (fresh * INPUT_USD + cached * CACHE_INPUT_USD) / 1e6


# ---- 에이전트 멈춤 조건

def normalize_query(query: str) -> str:
    """같은 검색어인지 볼 때만 쓴다. 유니코드 정규화·소문자·공백."""
    text = unicodedata.normalize("NFC", query).lower()
    return re.sub(r"\s+", " ", text).strip(" .?!")


def repeat_count(queries: list[str]) -> int:
    """앞에서 이미 쓴 검색어를 다시 쓴 횟수."""
    seen: set[str] = set()
    repeats = 0
    for query in queries:
        key = normalize_query(query)
        if key in seen:
            repeats += 1
        seen.add(key)
    return repeats


def tools_to_run(tool_calls: int, requested: int) -> int:
    """이번 응답의 함수 호출 중 실행할 개수(나머지는 실행하지 않음)."""
    return max(0, min(requested, MAX_TOOL_CALLS - tool_calls))


def stop_reason(tool_calls: int, model_calls: int, input_tokens: int,
                repeats: int) -> str | None:
    """루프를 멈추고 마지막 답을 강제할 까닭. 없으면 None."""
    if repeats >= 2:
        return REPEATED
    if tool_calls >= MAX_TOOL_CALLS:
        return TOOL_LIMIT
    if model_calls >= MAX_MODEL_CALLS - 1:
        return MODEL_LIMIT
    if input_tokens >= MAX_INPUT_TOKENS:
        return TOKEN_LIMIT
    return None


# ---- 위치 실험

def place(order: list[str], target: str, where: str) -> list[str]:
    """target 조문만 where로 옮기고 나머지는 원래 순서."""
    rest = [a for a in order if a != target]
    spot = {"맨 앞": 0, "가운데": len(rest) // 2, "맨 끝": len(rest)}
    rest.insert(spot[where], target)
    return rest


def seeded_subset(ids: list[str], n: int) -> list[str]:
    """시드 0으로 n개를 뽑아 원래 차례대로 돌려준다."""
    if n >= len(ids):
        return list(ids)
    picked = set(random.Random(SEED).sample(ids, n))
    return [i for i in ids if i in picked]


def position_size(committed_usd: float, per_call_usd: float) -> int:
    """위치 실험 문항 수. 0이면 돌리지 않고 작가에게 알린다.

    committed_usd = 이미 쓴 돈 + 위치 실험 밖에서 아직 쓸 추정.
    per_call_usd = 위치 실험 한 번(생성 + 정답성 채점) 추정.
    """
    for n in (POSITION_ITEMS, POSITION_ITEMS_SMALL):
        cost = n * len(POSITIONS) * POSITION_RUNS * per_call_usd
        if committed_usd + cost <= BUDGET_USD:
            return n
    return 0
