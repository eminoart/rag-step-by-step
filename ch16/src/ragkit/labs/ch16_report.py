"""16장 4~5절: 네 데이터 점수와 16장 결과로 최종 보고서를 만든다.

uv run python -m ragkit.labs.ch16_report

reports/numbers.toml(앞 장 _output에서 옮긴 숫자와 출처 줄)과 16장
칸 재생(ch16_port.evaluate, 0원)으로 reports/final.md를 다시 쓴다.
숫자를 고치려면 final.md가 아니라 원래 장의 출력과 numbers.toml을
고친다. 빈 틀은 reports/TEMPLATE.md(손으로 씀).
"""

import json
import re
import tomllib
from pathlib import Path

from ragkit.config import ANSWER_MODEL
from ragkit.cost import estimate_usd
from ragkit.eval.bootstrap import Interval
from ragkit.labs.ch16_cells import (
    ANSWER_CACHE, PRICES, answer_usd, diffs, fmt,
)
from ragkit.labs.ch16_latency import RECORD
from ragkit.labs.ch16_lines import DIRECT as DIRECT_LINES
from ragkit.labs.ch16_lines import PORT, REUSED, count
from ragkit.labs.ch16_port import NAMES, Result, evaluate, score
from ragkit.labs.ch16_rules import (
    DEFAULT, DIRECT, JUDGED, TUNED, made_difference,
)
from ragkit.llm import Usage
from ragkit.obs import p50_p95

REPORTS = Path("reports")
NUMBERS = REPORTS / "numbers.toml"
FINAL = REPORTS / "final.md"
HEAD_METRICS = ("Hit@1", "정답성", "다중 홉 정답성")  # 첫 쪽 기본 지표


def part1_usd() -> float:
    """1부 최종(5장 ③) 질문당 답 생성 비용: 기록 토큰으로 다시 셈."""
    from ragkit.labs.answer_runs import prepare
    from ragkit.labs.grading import FINAL as PART1_FINAL
    from ragkit.labs.grading import run_variant

    setup = prepare()
    run_variant(setup, PART1_FINAL)
    total = sum(estimate_usd(e.model, Usage(e.input_tokens,
                                            e.output_tokens), PRICES)
                for e in setup.costs.entries
                if e.kind == "generate" and e.model == ANSWER_MODEL)
    return total / len(setup.items)


def run_date() -> str:
    """16장 답을 받은 마지막 날(보고서가 날마다 달라지지 않게)."""
    lines = ANSWER_CACHE.read_text("utf-8").splitlines()
    return max(json.loads(x)["created_at"][:10] for x in lines if x)


def part(numbers: dict, key: str) -> dict:
    return next(p for p in numbers["part"] if p["key"] == key)


def judged(diff: str) -> str:
    """짝 차이 글에 4장 판단 라벨을 붙인다(끝이 0에 닿으면 구분 안 됨)."""
    found = re.findall(r"[+-]\d+\.\d+", diff)
    if len(found) != 3:
        return diff  # '같은 칸' 같은 글은 그대로
    low, high = float(found[1]), float(found[2])
    seen = Interval(0.0, low, high).excludes_zero()
    return f"{diff}, {'차이 보임' if seen else '구분 안 됨'}"


def head_cell(m: dict) -> str:
    if m["base"] == "-":  # 기준선에 없는 지표는 최종만
        return f"{m['label']} {m['final']} ({m['diff']})"
    return (f"{m['label']} {m['base']} → {m['final']} "
            f"({judged(m['diff'])})")


def first_page(numbers: dict, usd: dict[str, str]) -> list[str]:
    out = ["| 데이터 | 평가 세트 | 기준선 → 최종 | 주요 지표: 기준선 → "
           "최종 (짝 차이) | 질문당 답 비용 |", "|---|---|---|---|---|"]
    for part in numbers["part"]:
        heads = part.get("head", HEAD_METRICS)
        shown = [m for m in part["metric"] if m["label"] in heads]
        lines = [head_cell(m) for m in shown]
        if "head_note" in part:  # 3부: 지표가 캐시 전 값임을 밝힌다
            lines = [part["head_note"], *lines, part["after_cache"]]
        cells = "<br>".join(lines)
        out.append(f"| {part['key']} {part['data']} | {part['evalset']} "
                   f"| {part['baseline']} → {part['final']} | {cells} "
                   f"| {usd[part['key']]} |")
    return out


def changed(numbers: dict) -> list[str]:
    out = ["| 데이터 | 바꾼 것 | 출처 |", "|---|---|---|"]
    for p in numbers["part"]:
        where = p.get("changed_source", p["source"])
        out.append(f"| {p['key']} | {p['changed']} | `{where}` |")
    return out


def rejected(numbers: dict) -> list[str]:
    out = ["| 장 | 재 본 것 | 결과(결과 전 규칙) | 출처 |",
           "|---|---|---|---|"]
    for r in numbers["rejected"]:
        out.append(f"| {r['chapter']} | {r['what']} | {r['result']} | "
                   f"`{r['source']}` |")
    return out


def framework(result: Result, lines: tuple[int, int, int],
              p95: dict[str, str]) -> list[str]:
    runs = (result.base, result.default, result.tuned)
    out = [f"| 지표 | {DIRECT} | {DEFAULT} | {TUNED} |",
           "|---|---|---|---|"]
    for m in ("hit@1", "mrr@10", "recall@5", "correct", "faithful",
              "refuse_no", "cite_rule"):
        out.append(f"| {NAMES[m]} | "
                   + " | ".join(score(r, m) for r in runs) + " |")
    out.append("| 질문당 답 비용 | "
               + " | ".join(f"${answer_usd(r):.6f}" for r in runs) + " |")
    if p95:
        out.append(f"| 질문당 p95(캐시 없이, 보고만) | {p95[DIRECT]} | - | "
                   f"{p95[TUNED]} |")
    direct, port, reused = lines
    out.append(f"| 코드 줄 수(청킹·임베딩·검색·생성) | {direct} | "
               f"{port}(새로 짠 줄) | {port} + ragkit에서 가져다 쓴 "
               f"{reused} |")
    out += ["", f"- 판정(결과 전 규칙): **{result.verdict}**"]
    first = diffs(result.base, result.default, JUDGED)
    ratio = answer_usd(result.default) / answer_usd(result.base)
    out.append("- 기본값 − 직접: " + " · ".join(
        f"{NAMES[m]} {fmt(first[m])}" for m in JUDGED)
        + f". 기본값 칸은 청크 {len(result.default.chunks)}개(문서 "
        f"{len(result.base.docs)}개)라 문서가 통째로 문맥에 들어가고, "
        f"답 비용은 {ratio:.2f}배. 규칙은 재현만 판정하므로 이 칸은 "
        "채택 후보로 보지 않았다")
    tuned = diffs(result.base, result.tuned, JUDGED)
    out.append("- 맞춤 − 직접: " + " · ".join(
        f"{NAMES[m]} {fmt(tuned[m])}" for m in JUDGED))
    moved = [r for r in result.rungs if r.run is not None]
    prev = result.default
    found = []
    for rung in moved:
        if made_difference(diffs(prev, rung.run, JUDGED)):
            found.append(rung.step.name)
        prev = rung.run
    if result.rungs:
        names = ", ".join(found) if found else "없음(하나씩은 구분 안 됨)"
        out.append(f"- 점수를 가른 숨은 기본값(앞 단계 대비 구분됨): "
                   f"{names}. 좇은 단계 {len(moved)}개")
    return out


def limits(numbers: dict) -> list[str]:
    return [f"- {x['chapter']}: {x['text']} (`{x['source']}`)"
            for x in numbers["limit"]]


def render(numbers: dict, result: Result, usd: dict[str, str],
           lines: tuple[int, int, int], p95: dict[str, str]) -> str:
    today = run_date()
    body = [
        "# 사내 문서 RAG 개선 보고서(본보기)", "",
        "<!-- labs.ch16_report가 reports/numbers.toml과 16장 재생으로 "
        "만든다. 손으로 고치지 않는다 -->", "",
        f"16장 실행일 {today} · 패키지 ragkit · 답 모델 {ANSWER_MODEL} · "
        "채점 judge-v2(gemini-3.8-flash)", "",
        "## 한 쪽 요약", "",
        "**결론** 네 종류 문서에서 점수를 움직인 것은 데이터와 규칙"
        "(PDF 읽기·버전 필터)이었다. 1부 거절 규칙은 답 없음 "
        "거절률을 0.80에서 1.00으로 올렸지만 답 없음이 10문항뿐이라 "
        "짝 차이 구간이 0에 닿아 '구분 안 됨'이다. 검색·답 쪽 고급 "
        "기법(하이브리드·오픈 리랭커·질의 변환·미세조정·그래프·에이전트·"
        "긴 문맥)은 결과 전에 정한 규칙을 넘지 못해 넣지 않았다. 9장 "
        "LLM 순위는 규칙은 넘었지만 질문마다 API 호출이 늘어 운영상 "
        "넣지 않았다. 운영 쪽에서는 13장 캐시를 넣었다.", "",
        *first_page(numbers, usd), "",
        "- 부마다 문서와 질문이 달라 부끼리 점수를 견주지 않는다. "
        "비교는 같은 부 안에서 같은 문항끼리 짝지은 차이만 쓴다.",
        "- 점수 [95% 구간], 차이는 짝지은 부트스트랩(1,000번·시드 0).",
        "- 질문당 답 비용은 실행일 단가, 채점 뺌. 데이터마다 잰 방법:",
        *[f"  - {p['key']}: {p['cost_note']}" for p in numbers["part"]],
        "",
        "## 1. 문제", "",
        "데모 질문은 되는데 실제 질문에서 틀리고, 어디를 고칠지 모른다. "
        "그래서 고치기 전에 잴 수 있게 만들었다.", "",
        "## 2. 잰 것", "",
        "- 데이터마다 평가 세트를 만들고 사람 검토 뒤 동결했다(위 표).",
        "- 검색은 Hit@1·MRR@10·Recall@5(규칙), 답은 정답성·충실도"
        "(judge-v2)와 거절률·인용 정확도(규칙).",
        "- 바꿀 때마다 판정 규칙을 결과 전에 커밋하고, 기준선 대비 짝 "
        "차이 구간으로 넣을지 정했다.", "",
        "## 3. 바꾼 것과 버린 대안", "",
        "### 바꾼 것", "", *changed(numbers), "",
        "### 재 보고 넣지 않은 결정", "", *rejected(numbers), "",
        "### 프레임워크로 다시 짜기(2부 최종, LangChain)", "",
        "PDF 읽기와 평가는 그대로 두고 청킹·임베딩·검색·생성만 "
        "LangChain으로 다시 짰다(16장).", "",
        *framework(result, lines, p95), "",
        "## 4. 남은 한계", "", *limits(numbers), "",
        "## 출처", "",
        "- 숫자: `reports/numbers.toml`의 각 줄이 가리키는 장 출력"
        "(`code/chNN/_output/`), 16장은 `labs.ch16_port` 재생",
        "- 판정 규칙: 각 장 `labs/*_rules.py`(결과 전 커밋)", "",
    ]
    return "\n".join(body)


def latency() -> dict[str, str]:
    """ch16_latency 기록이 있으면 칸별 p95(ms)."""
    if not RECORD.exists():
        return {}
    rows = [json.loads(x) for x in
            RECORD.read_text("utf-8").splitlines() if x]
    out = {}
    for cell in (DIRECT, TUNED):
        ms = [r["ms"] for r in rows
              if r["cell"] == cell and r["status"] == "ok"]
        out[cell] = f"{p50_p95(ms)[1]:,.0f}ms"
    return out


def main() -> None:
    numbers = tomllib.loads(NUMBERS.read_text("utf-8"))
    result = evaluate()
    usd = {"1부": f"${part1_usd():.6f}(기록 토큰)",
           "2부": f"${answer_usd(result.base):.6f}(기록 토큰)",
           "3부": part(numbers, "3부")["cost"],
           "4부": part(numbers, "4부")["cost"]}
    lines = (count(DIRECT_LINES), count(PORT), count(REUSED))
    FINAL.write_text(render(numbers, result, usd, lines, latency()),
                     "utf-8")
    print(f"[보고서] {FINAL} 다시 씀")
    print(f"  판정 {result.verdict}, 질문당 답 비용 " + " · ".join(
        f"{k} {v}" for k, v in usd.items()))


if __name__ == "__main__":
    main()
