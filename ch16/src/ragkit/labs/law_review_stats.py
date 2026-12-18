"""law-v1 1차 검토에서 다중 홉이 얼마나 한 조문으로 풀렸나(14장).

uv run python -m ragkit.labs.law_review_stats

검토 시트(evalsets/review/law-v1-review.csv)의 본·예비 묶음에서 LLM이
'다중 홉'으로 만든 문항의 판정을 센다. 유형을 단일 홉으로 바꾼 문항은
검토자 메모로 까닭을 나눈다(규칙은 아래, 메모를 사람이 쓴 그대로 읽음).
  (나) 이어 붙임     메모에 '이어 붙인'이 있음: 한 조문씩 따로 풀리는
                     두 물음을 한 질문으로 이은 꼴
  (가) 하위 법령 혼자 (나)가 아니고 근거가 법령 단계 둘 이상(위임 태그):
                     위임받은 시행령·규칙 조문이 혼자 답이 됨
  (다) 같은 단계 한 조문 그 밖: 같은 법령 단계 안의 한 조문에 답이 다 있음
키·API가 필요 없다. 추가 묶음(2차)은 세지 않는다.
"""

from collections import Counter

from ragkit.eval.law_set import MULTI, SINGLE
from ragkit.eval.review_sheet import read_review
from ragkit.labs.make_law_evalset import SHEET

FIRST = ("본", "예비")
REASONS = {"나": "이어 붙임(한 조문씩 풀리는 두 물음)",
           "가": "하위 법령 조문 혼자 답이 됨(위임)",
           "다": "같은 단계 한 조문에 답이 다 있음"}


def reason_of(row: dict) -> str:
    if "이어 붙인" in row["메모"]:
        return "나"
    return "가" if "위임" in row["태그"] else "다"


def main() -> None:
    rows = [r for r in read_review(SHEET) if r["묶음"] in FIRST
            and r["태그"].startswith(MULTI) and r["판정"].strip()]
    turned = [r for r in rows if r["고친 유형"].strip() == SINGLE]
    dropped = [r for r in rows if r["판정"].strip() == "버림"]
    stay = len(rows) - len(turned) - len(dropped)
    share = len(turned) / len(rows)
    print(f"[1차 검토] LLM이 다중 홉으로 만든 {len(rows)}문항"
          f"(본 {sum(r['묶음'] == '본' for r in rows)} + 예비 "
          f"{sum(r['묶음'] == '예비' for r in rows)})")
    print(f"  단일 홉으로 바뀜 {len(turned)} ({share:.1%}), 버림 "
          f"{len(dropped)}, 다중 홉으로 남음 {stay}")
    by_group = Counter(r["묶음"] for r in turned)
    print("  바뀐 것 묶음별: " + ", ".join(
        f"{g} {by_group[g]}" for g in FIRST))
    print("[까닭] 검토자 메모로 나눔")
    count = Counter(reason_of(r) for r in turned)
    for key, label in REASONS.items():
        ids = [r["id"] for r in turned if reason_of(r) == key]
        print(f"  ({key}) {label}: {count[key]} — {', '.join(ids)}")
    deleg = sum("위임" in r["태그"] for r in rows)
    deleg_turned = sum("위임" in r["태그"] for r in turned)
    print(f"[위임 태그] 다중 홉 {len(rows)} 중 위임 {deleg}, 그중 단일 "
          f"홉으로 바뀜 {deleg_turned} ({deleg_turned / deleg:.1%}). 같은 "
          f"법 안 {len(rows) - deleg} 중 {len(turned) - deleg_turned}")


if __name__ == "__main__":
    main()
