"""답변 지표(6장): 정답성·충실도·인용 정확도·거절 정확도.

문항마다 0/1(또는 0~1 비율)을 매기고, 평균과 구간은 4장 부트스트랩으로
낸다. 지표마다 해당하는 문항이 다르다.
  correct      정답성        답 있음 50문항(거절하면 틀림)
  faithful     충실도        답한 문항(주장 중 뒷받침 비율)
  cite_llm     인용(채점기)  답한 문항(문장 중 인용 청크에 있는 비율)
  cite_rule    인용(규칙)    답한 답 있음 문항(인용 청크가 덮은 근거
                             구간의 비율, 4장 구간 겹침 규칙)
  refuse_no    거절률        답 없음 10문항
  wrong_refuse 오거절률      답 있음 50문항
"""

import math
from dataclasses import dataclass, field

from ragkit.eval.bootstrap import Interval, bootstrap_ci
from ragkit.eval.judge import CORRECT, Check
from ragkit.eval.retrieval_metrics import score_item

ALL = "모두 뒷받침"
SOME = "일부"
NONE = "아님"
NOT_APPLICABLE = "해당 없음"  # 거절한 답(주장이 없음)
FAITH_LABELS = (ALL, SOME, NONE)


@dataclass
class Grade:
    """한 문항의 채점 결과(실행 기록에 이유와 함께 남긴다)."""

    id: str
    answerable: bool
    refused: bool
    verdict: str = ""  # 정답성 "맞음"·"틀림"
    reason: str = ""
    claims: list[Check] = field(default_factory=list)
    cites: list[Check] = field(default_factory=list)  # 문장마다
    cite_rule: float | None = None


def share(checks: list[Check]) -> float | None:
    """뒷받침된 비율. 대조할 것이 없으면 None."""
    if not checks:
        return None
    return sum(c.supported for c in checks) / len(checks)


def share_label(ratio: float | None) -> str:
    """뒷받침 비율을 사람 라벨과 같은 세 칸으로(1 모두, 0 아님)."""
    if ratio is None or math.isnan(ratio):
        return NOT_APPLICABLE
    if ratio == 1:
        return ALL
    return NONE if ratio == 0 else SOME


def faith_label(grade: Grade) -> str:
    if grade.refused:
        return NOT_APPLICABLE
    return share_label(share(grade.claims))


def evidence_covered(cited, item, all_chunks) -> float:
    """인용한 청크가 정답 근거 구간을 얼마나 덮었나(4장 규칙).

    검색 지표처럼 '덮었다 = 짧은 쪽의 50% 이상 겹침'을 쓴다. 인용
    청크를 순위 목록으로 넘기면 Recall@5가 곧 덮은 구간의 비율이다.
    """
    if not cited:
        return 0.0
    return score_item(cited, item.evidence, all_chunks, ks=(5,))[
        "recall@5"]


def scores(grade: Grade) -> dict[str, float]:
    """이 문항에 해당하는 지표만(해당 없으면 빠짐)."""
    s = {}
    if not grade.answerable:
        s["refuse_no"] = float(grade.refused)
    else:
        s["wrong_refuse"] = float(grade.refused)
        s["correct"] = float(not grade.refused
                             and grade.verdict == CORRECT)
    if grade.refused:
        return s
    for name, checks in (("faithful", grade.claims),
                         ("cite_llm", grade.cites)):
        if share(checks) is not None:
            s[name] = share(checks)
    if grade.answerable and grade.cite_rule is not None:
        s["cite_rule"] = grade.cite_rule
    return s


def values(grades: list[Grade], metric: str) -> list[float]:
    return [s[metric] for s in map(scores, grades) if metric in s]


def interval(grades: list[Grade], metric: str) -> Interval | None:
    """평균과 95% 구간(4장 bootstrap_ci). 해당 문항이 없으면 None."""
    v = values(grades, metric)
    return bootstrap_ci(v) if v else None


def paired_values(base: list[Grade], new: list[Grade], metric: str):
    """두 실행에서 같은 문항에 둘 다 값이 있는 것만 짝짓는다."""
    old = {g.id: scores(g) for g in base}
    pairs = [(old[g.id][metric], s[metric])
             for g, s in zip(new, map(scores, new))
             if metric in s and metric in old.get(g.id, {})]
    return [a for a, _ in pairs], [b for _, b in pairs]
