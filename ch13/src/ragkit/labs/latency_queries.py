"""지연 측정 질의 묶음을 만든다(12장, 점수표 밖).

uv run python -m ragkit.labs.latency_queries

평가 세트 질문 100개에 같은 질문을 다르게 쓴 변형 4개씩을 더해 약
500개. 100개로는 p95(느린 쪽 5%)가 질문 몇 개에 좌우되어 흔들린다.
변형은 합성 모델이 만들고(버전 번호는 그대로 둔다), 질의 벡터는
ch12-embed에 쌓는다. ANN 재현율과 지연만 재고 정답은 매기지 않는다.
"""

import json

from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.fintech import costs
from ragkit.labs.index_runs import LATENCY_SET
from ragkit.labs.make_evalset import synth_gemini
from ragkit.labs.techdocs import embed_llm, open_techdocs, read_docs, \
    version_of
from ragkit.pipeline import embed_texts

VARIANT_CACHE = "ch12-variants"
VARIANTS = 4
PROMPT = """\
아래 질문과 뜻이 같은 질문을 {n}개 다르게 써 주세요.
- 말투·어순·낱말을 바꾸되 묻는 것은 같게 둡니다.
- 판 번호(예: v1.35, 1.36)가 있으면 그대로 넣습니다. 없으면 넣지 않습니다.
- JSON 하나만: {{"questions": ["...", "..."]}}
[질문] {question}"""


def variants(llm, question: str) -> list[str]:
    text = llm.generate(PROMPT.format(n=VARIANTS, question=question)).text
    try:
        found = [str(q).strip() for q in json.loads(text)["questions"]]
    except (json.JSONDecodeError, KeyError, TypeError):
        return []
    return [q for q in found if q][:VARIANTS]


def main() -> None:
    items, meta = open_techdocs(read_docs())
    log = costs()
    llm = cached_gemini(VARIANT_CACHE, synth_gemini(), log)
    rows, same = [], 0
    with friendly_errors():
        for item in items:
            rows.append({"id": item.id, "question": item.question,
                         "source": "평가 세트"})
            for n, q in enumerate(variants(llm, item.question), 1):
                rows.append({"id": f"{item.id}-v{n}", "question": q,
                             "source": "변형"})
                same += version_of(q) == version_of(item.question)
        embed_texts(embed_llm(log), [r["question"] for r in rows],
                    "query")  # 벡터를 캐시에 쌓아 둔다
    LATENCY_SET.parent.mkdir(parents=True, exist_ok=True)
    with LATENCY_SET.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    asked = sum(version_of(r["question"]) is not None for r in rows)
    print(f"[질의 묶음] {meta['name']} {len(items)}개 + 변형 "
          f"{len(rows) - len(items)}개 = {len(rows)}개, 버전이 든 질의 "
          f"{asked}개")
    print(f"  변형 중 원래 질문과 버전(또는 버전 없음)이 같은 것 {same}개")
    print(f"[저장] {LATENCY_SET}")
    print_cost(llm)


if __name__ == "__main__":
    main()
