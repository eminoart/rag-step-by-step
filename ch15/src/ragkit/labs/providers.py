"""공급자 바꾸기(13장): 생성만 Gemini → OpenAI → Ollama로 바꿔 잰다.

uv run python -m ragkit.labs.providers

질의 임베딩·검색·프롬프트·답 형식(JSON 스키마)은 그대로 두고 생성
모델만 바꾼다(labs/ops.py의 answer_model 한 곳). 정답성은 첫 바퀴 답을
judge-v2로 매기고(Gemini는 12장 답 그대로), 지연·비용은 89문항 ×
3바퀴 기록(cache/ch13-latency-<공급자>.jsonl)에서 낸다. 기록이 없는
공급자는 '미실행'으로 찍는다.
"""

from dataclasses import dataclass

import numpy as np

from ragkit.config import JUDGE_MODEL
from ragkit.cost import load_prices
from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci
from ragkit.labs.common import friendly_errors
from ragkit.labs.fintech import print_cost
from ragkit.labs.latency import per_question
from ragkit.labs.ops import (
    LABEL, LATER, PROVIDERS, correct, grader, judge_usd, pipeline,
    record_path,
)
from ragkit.labs.techdocs import Setup, evalset_line, prepare
from ragkit.obs import p50_p95, read_traces, stage


@dataclass
class Measured:
    provider: str
    model: str
    correct: dict[str, float]  # 문항 id → 정답성(답 있는 문항)
    usd: dict  # 날 → 질문당 비용(채점 뺌)
    p50: float
    p95: float
    tokens: tuple[float, float]  # 생성 입력·출력(질문당 평균)


def answers(setup: Setup, provider: str, jg) -> dict[str, float]:
    """첫 바퀴 답(응답 캐시)을 다시 꺼내 정답성을 매긴다."""
    p = pipeline(setup, provider)
    marks = {}
    with friendly_errors():
        for item, vector in zip(setup.items, setup.queries):
            answer, _ = p.ask(item.question, vector)
            if item.answerable:
                marks[item.id] = correct(jg, item, answer)
    return marks


def measure(setup: Setup) -> list[Measured]:
    jg = grader(setup.log)
    out = []
    for provider in PROVIDERS:
        rows = read_traces(record_path(provider))
        if not rows:
            continue
        gen = [stage(r, "generate") for r in rows]
        p50, p95 = p50_p95([r["ms"] for r in rows])
        out.append(Measured(
            provider, gen[0]["model"], answers(setup, provider, jg),
            {None: per_question(rows), LATER: per_question(rows, LATER)},
            p50, p95,
            (np.mean([g["input_tokens"] for g in gen]),
             np.mean([g["output_tokens"] for g in gen])),
        ))
    return out


def diff(base: Measured, new: Measured) -> tuple[float, str]:
    """정답성 짝 차이(new − base)와 그 구간."""
    ids = list(base.correct)
    d = paired_diff_ci([base.correct[i] for i in ids],
                       [new.correct[i] for i in ids])
    return d.high, f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"


def table(results: list[Measured]) -> None:
    base = results[0]
    print("| 공급자 | 생성 모델 | 정답성 | 차이(− Gemini) | 질문당 비용 "
          f"(실행일 / {LATER}) | p50 ms | p95 ms | 생성 토큰 입력·출력 |")
    print("|---|---|---|---|---|---|---|---|")
    for m in results:
        ci = bootstrap_ci(list(m.correct.values()))
        d = "-" if m is base else diff(base, m)[1]
        print(f"| {LABEL[m.provider]} | {m.model} | {ci.mean:.2f} "
              f"[{ci.low:.2f}, {ci.high:.2f}] | {d} | "
              f"${m.usd[None]:.6f} / ${m.usd[LATER]:.6f} | "
              f"{m.p50:,.0f} | {m.p95:,.0f} | "
              f"{m.tokens[0]:,.0f} · {m.tokens[1]:,.0f} |")
    for provider in PROVIDERS:
        if provider not in {m.provider for m in results}:
            print(f"| {LABEL[provider]} | 미실행 | - | - | - | - | - | - |")


def notes(results: list[Measured]) -> None:
    prices = load_prices()
    lite = prices[results[0].model]
    for m in results[1:]:
        p = prices[m.model]
        if p["input"] and lite["input"]:
            print(f"[주의] {m.model} 단가는 {results[0].model}의 입력 "
                  f"{p['input'] / lite['input']:.1f}배·출력 "
                  f"{p['output'] / lite['output']:.1f}배인 다른 급이다")
    print(f"[한계] 다른 회사 답도 judge-v2({JUDGE_MODEL})가 매긴다. "
          "채점자가 자기 회사 답에 후할 수 있다(6장 두 번째 채점자)")
    if any(m.provider == "ollama" for m in results):
        print("[주의] Ollama 지연은 이 CPU(4코어, GPU 없음) 기준이며 운영 "
              "지연이 아니다. 비용 0은 API 요금만(전기·장비 값 뺌)")


def main() -> None:
    setup = prepare()
    print(evalset_line(setup) + ", 생성만 바꿈(임베딩·검색·답 형식 같음)")
    mark = len(setup.log.entries)
    results = measure(setup)
    table(results)
    notes(results)
    now, later = judge_usd(setup.log, mark)
    print(f"[채점 비용(운영 비용에서 뺌)] 처음 매겼다면 ${now:.4f}"
          f"(실행일) / ${later:.4f}({LATER})")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
