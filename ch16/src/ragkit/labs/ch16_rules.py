"""16장 판정 규칙 '프레임워크로 다시 짜면 같은 점수가 나오나'(13일차).

결과를 보기 전에 정해 이 파일만 따로 커밋한다(작가 결정 4). 칸,
숨은 기본값 후보와 좇는 차례, '같다'의 기준, 예산도 여기서 고정한다.

무엇을 LangChain에 맡기나(작가 결정 3)
  PDF 읽기(7장 pdfplumber 표 펴기)와 평가 하네스(4·6장, judge-v2)는
  ragkit 그대로. 그 사이 청킹·임베딩·검색·생성만 LangChain 부품으로
  다시 짠다. 생성은 기본값 칸에서도 답 형식만은 우리 ③ 구조화 출력
  (sentences·citations·refused JSON 스키마)을 쓴다. 인용·거절 칸이
  비지 않게 하려는 것이고, 그래서 문맥 조각 앞에 [번호]만 붙인다.

칸(CELLS). 평가 세트는 동결한 fintech-v1(76문항, 답 있음 67)
  직접(2부 최종)    11장 판정 '2부 최종 = 2부 기본' 그대로. 7장 ⑤ 칸
                    (표 펴기 읽기·조항 구조 청킹 500·최신 판만·
                    gemini-embedding-2 접두어·뜻 검색 상위 5·③ 구조화
                    출력·judge-v2)을 기록에서 재생한다. 다시 부르지 않음
  LangChain 기본값  아래 후보를 모두 LangChain 기본값으로 둔 칸
  LangChain 맞춤    아래 후보를 모두 우리 값으로 맞춘 칸
  모든 칸이 같은 답 모델(gemini-3.5-flash-lite)·같은 임베딩 모델
  (gemini-embedding-2, 3,072차원)·같은 채점(judge-v2)을 쓴다.

숨은 기본값 후보와 좇는 차례(LADDER). 앞 단계 위에 하나씩 더 맞춘다
  1 청크      4,000자·겹침 200·구분자 문단/줄/공백 → 500자·겹침 0·
              조항 머리(제N조·[별표]·표 N.·절 번호·md 제목)를 먼저
  2 k         4 → 5
  3 판 필터   없음 → 최신 판만(상태가 superseded인 문서 빼기)
  4 임베딩    task_type RETRIEVAL_DOCUMENT/QUERY, 접두어 없음 → 우리
              접두어('title: none | text: '·'task: search result |
              query: '). task_type은 LangChain이 늘 보내 끌 수 없으므로
              그대로 둔다
  5 프롬프트  langchain-classic 1.1.0 stuff 체인의 채팅 프롬프트(조각은
              [번호]만) → ragkit ③ 프롬프트(시스템 문장·문서 id·제목·
              규칙)
  6 온도      ChatGoogleGenerativeAI 기본 → 보내지 않음(우리)
  7 형식 검사 없음 → 5장 검사 넷, 걸리면 1회 다시 받고 또 걸리면 거절
  7단계까지 맞춘 것이 'LangChain 맞춤' 칸이다.
  설치한 판에서 LangChain 기본값이 이미 우리 값과 같은 후보는 칸을
  돌리지 않고 '같음'으로 적는다(차례에서 건너뜀). 확인은 API를 부르기
  전에 코드로 한다(same_already).
  진단 칸(맞춤 밖, 판정에 넣지 않음): 8 청크 경계 — ragkit 조항 구조
  청크를 그대로 LangChain Document로 넘긴다. 맞춤 칸이 직접과 구분될
  때만 돌려 남은 차이가 청크 경계 탓인지 본다. 이것이 마지막이다.

'같다'의 기준(SAME)
  두 칸의 짝 차이(같은 문항끼리, 부트스트랩 1,000번·시드 0) 95% 구간이
  Hit@1·MRR@10·정답성 셋 모두 0을 포함하면 '구분 안 됨'.
  Recall@5·충실도·거절률·인용 정확도(규칙)는 보고만 한다.

판정(작가 결정 4)
  ① 기본값 칸이 직접과 구분 안 됨 → '기본값으로 재현 성공'. 사다리
    중간 칸은 돌리지 않는다(맞춤 칸은 표의 칸이라 돌린다)
  ② 아니면 사다리를 1→7 차례로 모두 돌린다(멈추지 않음. 후보 목록
    밖으로는 좇지 않는다). 한 단계가 '차이를 만들었다' = 바로 앞 단계
    대비 짝 차이 구간이 판정 지표 셋 중 하나라도 0을 넘지 않음
  ③ 맞춤 칸이 직접과 구분 안 됨 → '맞춤으로 재현 성공'
    구분됨 → 진단 칸을 돌리고 '남은 차이'로 그대로 보고(더 좇지 않음)
  결론 문장 틀: "프레임워크로 짜도 된다. 다만 하네스로 재고, 기본값을
  꺼내 적어 둔다."는 ③이 재현 성공일 때만 쓴다.

함께 적는 열(보고만): 코드 줄 수(같은 기능 범위 — 청킹·임베딩·검색·
생성. 파싱·평가는 양쪽 다 뺌. 빈 줄·주석·문서 문자열 제외, 세는
스크립트는 labs.ch16_lines), 원인 좇은 단계 수(실제로 돌린 사다리
칸 수), 질문당 p95(직접·맞춤을 같은 시간대에 문항마다 번갈아 한 번씩
캐시 없이 불러 잼, 점수에는 쓰지 않음).

예산: API 상한 BUDGET_USD(실행일 단가, 채점 포함). 채점은 기본값·맞춤
칸은 정답성 + 충실도, 사다리 중간 칸·진단 칸은 정답성만. 칸을 돌리기
전에 '쓴 돈 + 남은 칸 추정'이 상한을 넘을 것 같으면 기본값 칸 채점을
정답성만으로 줄인다(편집장 기본값). 그래도 넘을 것 같으면 멈추고
보고한다.
"""

from dataclasses import dataclass, replace

from ragkit.eval.bootstrap import Interval

EVALSET = "fintech-v1"
ANSWER_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-2"

DIRECT = "직접(2부 최종)"
DEFAULT = "LangChain 기본값"
TUNED = "LangChain 맞춤"
DIAGNOSTIC = "진단: 청크 경계"
CELLS = (DIRECT, DEFAULT, TUNED)

JUDGED = ("hit@1", "mrr@10", "correct")  # 판정 지표
REPORTED = ("recall@5", "faithfulness", "refusal", "false_refusal",
            "cite_rule")  # 보고만

BUDGET_USD = 3.0


@dataclass(frozen=True)
class Settings:
    """LangChain 판에서 숨은 기본값이 될 수 있는 설정 하나 묶음."""

    chunk_size: int
    chunk_overlap: int
    separators: str  # "기본"(문단·줄·공백) 또는 "조항"
    k: int  # 답에 넣는 조각 수
    latest_only: bool
    embed_prefix: bool  # 우리 접두어를 글 앞에 붙이나
    prompt: str  # "langchain" 또는 "ragkit"
    temperature: str  # "기본"(LangChain에 맡김) 또는 "보내지 않음"
    check_retry: bool  # 5장 형식 검사·1회 재시도
    ragkit_chunks: bool = False  # 진단 칸만 True


DEFAULT_SETTINGS = Settings(
    chunk_size=4000, chunk_overlap=200, separators="기본", k=4,
    latest_only=False, embed_prefix=False, prompt="langchain",
    temperature="기본", check_retry=False,
)


@dataclass(frozen=True)
class Step:
    """사다리 한 칸: 이름과 우리 값으로 바꾸는 설정."""

    number: int
    name: str
    langchain: str  # LangChain 기본값(사람이 읽는 말)
    ours: str  # 우리 값(사람이 읽는 말)
    change: dict


LADDER = (
    Step(1, "청크", "4,000자·겹침 200·문단/줄/공백",
         "500자·겹침 0·조항 머리 먼저",
         {"chunk_size": 500, "chunk_overlap": 0, "separators": "조항"}),
    Step(2, "k", "4", "5", {"k": 5}),
    Step(3, "판 필터", "없음", "최신 판만", {"latest_only": True}),
    Step(4, "임베딩 접두어", "task_type만, 접두어 없음",
         "접두어(task_type은 그대로)", {"embed_prefix": True}),
    Step(5, "프롬프트", "langchain-classic stuff 채팅 프롬프트",
         "ragkit ③ 프롬프트", {"prompt": "ragkit"}),
    Step(6, "온도", "ChatGoogleGenerativeAI 기본", "보내지 않음",
         {"temperature": "보내지 않음"}),
    Step(7, "형식 검사", "없음", "검사 넷 + 1회 재시도",
         {"check_retry": True}),
)
DIAGNOSTIC_STEP = Step(8, "청크 경계", "LangChain 분할기",
                       "ragkit 조항 구조 청크 그대로",
                       {"ragkit_chunks": True})


def ladder() -> list[tuple[Step, Settings]]:
    """차례대로 하나씩 더 맞춘 설정. 마지막이 맞춤 칸."""
    out, settings = [], DEFAULT_SETTINGS
    for step in LADDER:
        settings = replace(settings, **step.change)
        out.append((step, settings))
    return out


TUNED_SETTINGS = ladder()[-1][1]
DIAGNOSTIC_SETTINGS = replace(TUNED_SETTINGS, **DIAGNOSTIC_STEP.change)


def same_already(step: Step, langchain_temperature) -> bool:
    """설치한 판의 LangChain 기본값이 이미 우리 값과 같은 후보.
    지금 코드로 미리 알 수 있는 것은 온도뿐이다(우리는 보내지 않음 =
    None). 같으면 그 단계 칸을 돌리지 않는다."""
    return step.name == "온도" and langchain_temperature is None


# ---- 판정

def indistinct(diffs: dict[str, Interval]) -> bool:
    """판정 지표 셋의 짝 차이 구간이 모두 0을 포함하면 구분 안 됨."""
    return all(not diffs[m].excludes_zero() for m in JUDGED)


def made_difference(diffs: dict[str, Interval]) -> bool:
    """바로 앞 단계 대비 판정 지표 하나라도 구간이 0을 넘지 않음."""
    return not indistinct(diffs)


def run_ladder(default_vs_direct: dict[str, Interval]) -> bool:
    """기본값이 직접과 구분되면 사다리를 돌린다(판정 ②)."""
    return not indistinct(default_vs_direct)


def verdict(default_vs_direct: dict[str, Interval],
            tuned_vs_direct: dict[str, Interval]) -> str:
    if indistinct(default_vs_direct):
        return "기본값으로 재현 성공"
    if indistinct(tuned_vs_direct):
        return "맞춤으로 재현 성공"
    return "맞춤도 구분됨: 남은 차이 보고"


def run_diagnostic(tuned_vs_direct: dict[str, Interval]) -> bool:
    return not indistinct(tuned_vs_direct)


# ---- 채점 범위와 예산

def grades_faithfulness(cell: str, over_budget: bool = False) -> bool:
    """충실도까지 채점하나. 기본값·맞춤 칸만(예산이 모자라면 맞춤만)."""
    if cell == TUNED:
        return True
    return cell == DEFAULT and not over_budget


def over_budget(spent: float, remaining_estimate: float) -> bool:
    return spent + remaining_estimate > BUDGET_USD
