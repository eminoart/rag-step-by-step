"""상자: 직접 구현 대 Ragas 맞대기(6장, 결정 day5-9).

uv sync --group ragas
uv run python -m ragkit.labs.ragas_box

사람 라벨 표본 30건을 Ragas 0.4.4로도 채점해 우리 점수와 나란히 놓는다.
채점 모델은 우리와 같은 gemini-3.8-flash. 지표는 둘이다.
  Faithfulness        답의 주장 중 '검색 문맥 전체'(상위 5개)로
                      뒷받침되는 비율. 우리 충실도는 '인용한 청크'
  FactualCorrectness  답과 기대 답을 주장으로 쪼개 맞대 F1(0~1).
                      우리 정답성은 맞음/틀림 하나
Ragas는 우리 응답 캐시를 거치지 않아, 결과를 cache/ch06-ragas.json에
문항별로 저장해 두고 다음부터는 거기서 읽는다(키 없이 재생).
"""

import asyncio
import json
import math
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from ragkit.config import CACHE_DIR, JUDGE_MODEL, read_api_key
from ragkit.cost import estimate_usd, load_prices
from ragkit.eval.answer_metrics import faith_label, share, share_label
from ragkit.eval.bootstrap import bootstrap_ci
from ragkit.eval.labels import load_sample, read_labels
from ragkit.labs.agreement import agree, fmt
from ragkit.labs.answer_runs import Setup, prepare, print_costs
from ragkit.labs.grading import (
    FINAL, correct_label, grade_row, make_judge, run_variant,
)
from ragkit.labs.label_sheet import SAMPLE_FILE, sheet_path
from ragkit.llm import Usage

RESULTS = CACHE_DIR / "ch06-ragas.json"
MARK = re.compile(r"\s*\[\d+\]")
PARALLEL = 4  # 동시에 채점할 문항 수


def ragas_version() -> str:
    return version("ragas")


def load_results(path: Path = RESULTS) -> dict:
    if not path.exists():
        return {"items": {}}
    return json.loads(path.read_text("utf-8"))


class UsageTap:
    """Ragas가 부르는 generate_content의 토큰을 센다(비용 계산용)."""

    def __init__(self, client):
        self.calls, self.input, self.output = 0, 0, 0
        for models in (client.models, client.aio.models):
            models.generate_content = self.wrap(models.generate_content)

    def count(self, response) -> None:
        meta = response.usage_metadata
        self.calls += 1
        self.input += meta.prompt_token_count or 0
        self.output += ((meta.candidates_token_count or 0)
                        + (meta.thoughts_token_count or 0))

    def wrap(self, call):
        if asyncio.iscoroutinefunction(call):
            async def counted(*args, **kwargs):
                response = await call(*args, **kwargs)
                self.count(response)
                return response
        else:
            def counted(*args, **kwargs):
                response = call(*args, **kwargs)
                self.count(response)
                return response
        return counted


def ragas_metrics():
    """Ragas 지표 둘. 없으면 설치 안내를 찍고 멈춘다."""
    try:
        from google import genai
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            FactualCorrectness, Faithfulness,
        )
    except ImportError:
        raise SystemExit("Ragas가 설치되어 있지 않습니다: "
                         "uv sync --group ragas")
    client = genai.Client(api_key=read_api_key())
    tap = UsageTap(client)
    llm = llm_factory(JUDGE_MODEL, provider="google", client=client)
    return Faithfulness(llm=llm), FactualCorrectness(llm=llm), tap


async def score_one(metrics, gate, item, response, contexts) -> dict:
    faith, fact, _ = metrics
    async with gate:
        f = await faith.ascore(user_input=item.question, response=response,
                               retrieved_contexts=contexts)
        c = await fact.ascore(response=response, reference=item.answer)
    return {"faithfulness": f.value, "factual_correctness": c.value}


async def score_missing(setup: Setup, rows, missing, metrics) -> dict:
    gate = asyncio.Semaphore(PARALLEL)
    jobs = {}
    for i in missing:
        row = rows[i]
        contexts = [h.chunk.text for h in setup.hits(row.item)]
        response = MARK.sub("", row.text)
        jobs[i] = score_one(metrics, gate, row.item, response, contexts)
    found = await asyncio.gather(*jobs.values())
    return dict(zip(jobs, found))


def run_ragas(setup: Setup, rows, ids) -> dict:
    """저장된 결과에 없는 문항만 Ragas로 채점해 더한다."""
    saved = load_results()
    missing = [i for i in ids if i not in saved["items"]]
    if not missing:
        print(f"[Ragas] 저장된 결과에서 {len(ids)}건을 읽음"
              f"({RESULTS}, API 0회)")
        return saved
    metrics = ragas_metrics()
    tap = metrics[2]
    saved["items"] |= asyncio.run(score_missing(setup, rows, missing,
                                                metrics))
    usd = estimate_usd(JUDGE_MODEL, Usage(tap.input, tap.output),
                       load_prices())
    saved |= {"ragas": ragas_version(), "model": JUDGE_MODEL,
              "contexts": "검색 상위 5개", "created_at": _now()}
    saved.setdefault("usage", []).append({
        "items": len(missing), "calls": tap.calls,
        "input_tokens": tap.input, "output_tokens": tap.output,
        "usd": round(usd, 6)})
    RESULTS.write_text(json.dumps(saved, ensure_ascii=False, indent=1)
                       + "\n", "utf-8")
    print(f"[Ragas] {len(missing)}건 채점: API {tap.calls}회, 입력 "
          f"{tap.input:,} / 출력 {tap.output:,}토큰, 추정 ${usd:.4f}")
    return saved


def mean_ci(values: list[float]) -> str:
    v = [x for x in values if x is not None and not math.isnan(x)]
    if not v:
        return "-"
    ci = bootstrap_ci(v)
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}] ({len(v)}건)"


def main() -> None:
    setup = prepare()
    sample = load_sample(SAMPLE_FILE)
    ids = [s["id"] for s in sample["items"]]
    rows = {r.item.id: r for r in run_variant(setup, FINAL)}
    judge = make_judge(setup)
    grades = {i: grade_row(judge, setup, rows[i]) for i in ids}
    saved = run_ragas(setup, rows, ids)
    ragas = {i: saved["items"][i] for i in ids}
    print(f"[상자] 같은 {len(ids)}건, 채점 {JUDGE_MODEL}, "
          f"ragas {saved.get('ragas', '?')}")
    print("| 지표 | 우리 | Ragas |")
    print("|---|---|---|")
    ours_f = [share(grades[i].claims) for i in ids]
    print(f"| 충실도 | {mean_ci(ours_f)} 인용 청크 대비 | "
          f"{mean_ci([ragas[i]['faithfulness'] for i in ids])} "
          "검색 문맥 5개 대비 |")
    ours_c = [float(correct_label(grades[i]) == "맞음") for i in ids]
    print(f"| 정답성 계열 | {mean_ci(ours_c)} 맞음 비율 | "
          f"{mean_ci([ragas[i]['factual_correctness'] for i in ids])} "
          "FactualCorrectness F1 |")
    print_far_apart(ids, grades, ragas)
    print_vs_humans(ids, ragas)
    print_costs(setup)


def print_far_apart(ids, grades, ragas) -> None:
    """충실도 세 칸이 갈린 문항. 거절한 답은 따로 센다."""
    refused = [i for i in ids if grades[i].refused]
    scored = [f"{ragas[i]['faithfulness']:.2f}" for i in refused]
    print(f"[거절한 답 {len(refused)}건] 우리는 충실도를 매기지 않고(주장 "
          f"없음), Ragas는 거절 문장도 채점: {', '.join(scored)}")
    apart = []
    for i in ids:
        ours = faith_label(grades[i])
        theirs = share_label(ragas[i]["faithfulness"])
        if i not in refused and ours != theirs:
            apart.append(f"{i} 우리 {ours} / Ragas {theirs}")
    print(f"[답한 문항 중 충실도 세 칸이 갈린 문항] {len(apart)}건")
    for line in apart:
        print(f"  {line}")


def print_vs_humans(ids, ragas) -> None:
    """저자 A가 매긴 문항만(결정 14로 8건). 작은 표본이라 구간이 넓다."""
    labels = read_labels(sheet_path("A"))
    done = [i for i in ids if labels[i].done()]
    if not done:
        print("[사람 라벨과] 저자 A가 매긴 문항이 없어 건너뜀")
        return
    human = {i: labels[i].faith for i in done}
    theirs = {i: share_label(ragas[i]["faithfulness"]) for i in done}
    found = agree(done, human, theirs)
    print(f"[사람 라벨과] 저자 A가 매긴 {len(done)}건만(작은 표본) "
          f"Ragas 충실도(세 칸) 대 저자 A: {fmt(found)}")
    for name in ("맞음", "틀림"):
        v = [ragas[i]["factual_correctness"] for i in done
             if labels[i].correct == name]
        print(f"  저자 A '{name}' 문항의 FactualCorrectness 평균: "
              f"{mean_ci(v)}")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


if __name__ == "__main__":
    main()
