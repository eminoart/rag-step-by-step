"""운영 판정(13장): 결과 전에 고정한 '잃지 않고 줄이기' 규칙으로 고른다.

uv run python -m ragkit.labs.ops_verdict

후보는 공급자 둘(OpenAI·Ollama, 기준선 = Gemini 89문항 × 3바퀴)과
캐시 칸 다섯(기준선 = 같은 흐름의 '캐시 없음')이다. 규칙은
labs/ops_rules.py(이 장의 실험을 돌리기 전에 커밋함).
"""

from ragkit.labs import cache_stream, providers
from ragkit.labs.fintech import print_cost
from ragkit.labs.ops import LABEL
from ragkit.labs.ops_rules import (
    BASELINE, LATENCY_BUDGET_MS, Candidate, checks, choose,
)
from ragkit.labs.techdocs import prepare
from ragkit.obs import p50_p95


def provider_candidates(results) -> list[Candidate]:
    base = results[0]
    return [Candidate(LABEL[m.provider], providers.diff(base, m)[0],
                      m.usd[None], m.p95, base.usd[None], base.p95)
            for m in results[1:]]


def cache_candidates(results) -> list[Candidate]:
    base = results[0]
    base_p95 = p50_p95(base.e2e_ms)[1]
    out = []
    for r in results[1:]:
        out.append(Candidate(
            r.cell.name, cache_stream.upper(base, r)[0], r.usd[None],
            p50_p95(r.e2e_ms)[1], base.usd[None], base_p95,
            r.version_wrong(), r.wrong_rate()))
    return out


def board(candidates: list[Candidate]) -> None:
    print("| 후보 | ① 정답성 위 끝 | ② 질문당 비용(기준선) | ③ p95 ms"
          "(기준선) | ④ 버전 짝·전체 잘못 적중 | 넘음 |")
    print("|---|---|---|---|---|---|")
    for c in candidates:
        ok = checks(c)
        wrong = "-" if c.version_wrong is None else \
            f"{c.version_wrong}건 · {c.wrong_rate:.1%}"
        mark = " ".join(k for k, v in ok.items() if v) or "-"
        print(f"| {c.name} | {c.upper:+.2f} | ${c.usd:.6f}"
              f"(${c.base_usd:.6f}) | {c.p95_ms:,.0f}"
              f"({c.base_p95_ms:,.0f}) | {wrong} | {mark} |")


def main() -> None:
    setup = prepare()
    measured = providers.measure(setup)
    stream = cache_stream.build(setup)
    cells = cache_stream.measure(stream)
    candidates = provider_candidates(measured) + cache_candidates(cells)
    print("[규칙] ① 정답성 짝 차이 위 끝 ≥ 0 ② 질문당 비용 ≤ 기준선 "
          "③ p95 ≤ 기준선 ④(캐시) 버전 짝 0건·전체 1% 이하 → 넘은 것 중 "
          "질문당 비용 최소")
    board(candidates)
    chosen = choose(candidates)
    print(f"→ {chosen}")
    pick = [c for c in candidates if c.name == chosen]
    p95 = pick[0].p95_ms if pick else measured[0].p95
    word = "넘음" if p95 > LATENCY_BUDGET_MS else "안"
    print(f"[지연 예산] {chosen} p95 {p95:,.0f}ms, 1초 예산 {word}"
          "(보고만)")
    if chosen == BASELINE:
        print("  넘은 후보가 없어 12장 3부 최종 칸을 그대로 쓴다")
    print_cost(setup.log)


if __name__ == "__main__":
    main()
