"""하드 네거티브 뽑기(부록 ① 2단계).

uv run python -m ragkit.labs.hard_negatives

학습 질문마다 2부 기본 검색(벡터 검색) 상위 10을 보고, 정답 문서가
아닌 청크 하나를 고른다. 형제 상품(체크카드 대 체크카드 플러스)이
있으면 먼저 고른다. 키 없이 캐시에서 재생한다.

--drop-shared(작가 결정 11, 판정 밖 참고): 정답 청크와 12자 넘는
같은 줄을 공유하는 후보(거짓 음성)를 건너뛰고 다음 후보로 바꾼다.
"""

import argparse
from collections import Counter

from ragkit.finetune.negatives import SHARED_MIN, TOP, shares_line
from ragkit.labs.fintech import costs, print_cost
from ragkit.labs.keyword import prepare
from ragkit.labs.model_runs import (
    clean_negatives, pair_negatives, pair_set,
)

WHY = ("형제 상품", "다른 문서", "같은 상품 다른 문서")


def main() -> None:
    p = argparse.ArgumentParser(description="부록 ① 하드 네거티브")
    p.add_argument("--doc", default="pds-09", help="예로 볼 정답 문서 id")
    p.add_argument("--drop-shared", action="store_true",
                   help="정답과 줄을 공유하는 네거티브를 거른다(참고 칸)")
    args = p.parse_args()
    log = costs()
    setup = prepare(log)
    ps = pair_set(setup, log)
    found = pair_negatives(setup, ps)
    if args.drop_shared:
        clean = clean_negatives(setup, ps)
        print_dropped(dropped(setup, found, clean))
        found = clean
    counts = Counter(n.why for n in found)
    print(f"[하드 네거티브] 학습 쌍 {len(ps.kept)}개, 2부 기본 검색 상위 "
          f"{TOP}에서 정답 문서가 아닌 청크 하나")
    print("  " + " · ".join(f"{w} {counts[w]}" for w in WHY)
          + f" · 못 찾음 {len(ps.kept) - len(found)}")
    show(setup, found, args.doc)
    print_cost(log)


def dropped(setup, before: list, after: list) -> dict:
    """거른 네거티브 수와 대체 방법(다음 후보로 바꿈 / 뺌)."""
    texts = [c.text for c in setup.dense.chunks]
    now = {(n.query, n.positive): n for n in after}
    out = {"dropped": Counter(), "replaced": Counter(), "removed": 0}
    for n in before:
        if not shares_line(texts[n.positive], texts[n.negative]):
            continue
        out["dropped"][n.why] += 1
        new = now.get((n.query, n.positive))
        if new is None:
            out["removed"] += 1
        else:
            out["replaced"][new.why] += 1
    return out


def print_dropped(d: dict) -> None:
    def parts(counts: Counter) -> str:
        return " · ".join(f"{w} {counts[w]}" for w in WHY)

    print(f"[거짓 음성 거르기] 정답 청크와 {SHARED_MIN}자 넘는 같은 줄을 "
          f"공유한 네거티브 {sum(d['dropped'].values())}개"
          f"({parts(d['dropped'])})")
    print(f"  대체: 상위 {TOP}의 다음 후보로 바꿈 "
          f"{sum(d['replaced'].values())}개({parts(d['replaced'])}), "
          f"남은 후보가 없어 학습에서 뺌 {d['removed']}개")
    print("  결과를 본 뒤 고친 칸(작가 결정 11): 판정에 쓰지 않는다")


def show(setup, found, doc_id: str) -> None:
    chunks, titles = setup.dense.chunks, setup.dense.titles()
    rows = [n for n in found if chunks[n.positive].doc_id == doc_id]
    if not rows:
        raise SystemExit(f"정답 문서가 {doc_id}인 학습 쌍이 없습니다. "
                         "--doc pds-09처럼 청크가 있는 문서를 주세요.")
    for n in rows[:3]:
        pos, neg = chunks[n.positive], chunks[n.negative]
        print(f"  질문: {n.query}")
        print(f"    정답    {pos.doc_id} {titles[pos.doc_id]}")
        print(f"    네거티브 {neg.doc_id} {titles[neg.doc_id]}({n.why})")


if __name__ == "__main__":
    main()
