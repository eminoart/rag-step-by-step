"""6장 실습이 같이 쓰는 준비: 채점기, 문항 채점, 점수 칸, 실행 기록.

채점할 답은 5장 그대로 다시 꺼낸다(캐시 재생): v0(2장 프롬프트)와
1부 최종(③ 구조화 출력, LLM만, 결정 day5-13). 채점 응답은
cache/ch06-judge.jsonl에, 두 번째 채점자(GPT) 응답은
cache/ch06-gpt.jsonl에 쌓인다.
"""

from ragkit.cache import CachedLLM
from ragkit.config import (
    ANSWER_MODEL, CACHE_DIR, GPT_JUDGE_MODEL, JUDGE_MODEL,
)
from ragkit.cost import CostLog
from ragkit.eval.answer_metrics import (
    Grade, evidence_covered, interval, paired_values, values,
)
from ragkit.eval.bootstrap import paired_diff_ci
from ragkit.eval.judge import CORRECT, WRONG, GptLLM, Judge
from ragkit.labs.answer_runs import (
    Row, Setup, make_answer_run, run_v0, run_variant,
)
from ragkit.labs.common import cached_gemini, friendly_errors
from ragkit.llm import GeminiLLM
from ragkit.pipeline import Hit

JUDGE_CACHE = "ch06-judge"
GPT_CACHE = "ch06-gpt"
FINAL = "json"  # 1부 최종 = ③ 구조화 출력, LLM만(5장)
RUNS = {"v0": "v0(2장 프롬프트)", "final": "③ 1부 최종(5장)"}
METRIC_NAMES = {
    "correct": "정답성", "faithful": "충실도",
    "refuse_no": "답 없음 거절률", "wrong_refuse": "답 있음 오거절률",
    "cite_llm": "인용 정확도(채점기)", "cite_rule": "인용 정확도(규칙)",
}


def judge_llm(costs: CostLog) -> CachedLLM:
    """채점 모델: 답변 모델과 다르게, 생각은 낮게, 출력은 JSON."""
    llm = GeminiLLM(JUDGE_MODEL, gen_config={
        "thinking_config": {"thinking_level": "low"},
        "response_mime_type": "application/json",
    })
    return cached_gemini(JUDGE_CACHE, llm, costs)


def make_judge(setup: Setup) -> Judge:
    return Judge(judge_llm(setup.costs))


def gpt_llm(costs: CostLog) -> CachedLLM:
    """두 번째 채점자(GPT): Gemini 채점기와 같게 생각 low, 출력 JSON."""
    llm = GptLLM(GPT_JUDGE_MODEL, gen_config={
        "reasoning": {"effort": "low"},
        "text": {"format": {"type": "json_object"}},
        # 응답 객체를 보관하지 않음(남용 감시 로그는 OpenAI 정책상
        # 최대 30일 보관될 수 있음)
        "store": False,
    })
    return CachedLLM(llm, CACHE_DIR / f"{GPT_CACHE}.jsonl", costs)


def make_gpt_judge(setup: Setup) -> Judge:
    """같은 기준표·틀·입력, 공급자만 다른 채점기."""
    return Judge(gpt_llm(setup.costs))


def answer_rows(setup: Setup) -> dict[str, list[Row]]:
    """채점할 두 실행의 60문항 답(5장 캐시에서)."""
    return {"v0": run_v0(setup), "final": run_variant(setup, FINAL)}


# ---- 한 문항 채점

def block(n: int, hit: Hit, titles: dict[str, str]) -> str:
    """5장 프롬프트와 같은 모양: [번호] 문서 id 제목 + 청크 글."""
    doc = hit.chunk.doc_id
    return f"[{n}] {doc} {titles[doc]}\n{hit.chunk.text}"


def cited(setup: Setup, row: Row) -> list[tuple[int, Hit]]:
    """답이 인용한 청크. v0는 번호가 없어 넣은 5개 전체를 근거로 본다."""
    hits = setup.hits(row.item)
    if row.answer is None:
        return list(enumerate(hits, 1))
    return [(n, hits[n - 1]) for n in row.answer.citations()
            if 1 <= n <= len(hits)]


def grade_row(judge: Judge, setup: Setup, row: Row) -> Grade:
    item = row.item
    grade = Grade(item.id, item.answerable, row.refused)
    if row.refused:  # 거절은 채점기를 부르지 않는다(거절 정확도가 잼)
        return grade
    titles = setup.titles()
    if item.answerable:
        v = judge.correctness(item, row.text)
        grade.verdict, grade.reason = v.label, v.reason
    sources = cited(setup, row)
    chunks = [block(n, h, titles) for n, h in sources]
    grade.claims = judge.faithfulness(item.question, row.text, chunks)
    if row.answer is None:  # v0는 문장별 인용이 없다
        return grade
    hits = dict(sources)
    pairs = [(s.text, "\n\n".join(block(n, hits[n], titles)
                                  for n in s.citations if n in hits))
             for s in row.answer.sentences]
    grade.cites = judge.citations(pairs)
    if item.answerable:
        grade.cite_rule = evidence_covered(
            [h.chunk for _, h in sources], item, setup.chunks)
    return grade


def grade_all(judge: Judge, setup: Setup, rows: list[Row]) -> list[Grade]:
    with friendly_errors():
        return [grade_row(judge, setup, row) for row in rows]


def correct_label(grade: Grade) -> str:
    """사람 라벨과 견줄 정답성. 거절은 답 없음 문항이면 맞음."""
    if grade.refused:
        return WRONG if grade.answerable else CORRECT
    return grade.verdict


# ---- 점수 칸

def count(grades: list[Grade], metric: str) -> str:
    """0/1 지표는 '맞은 수/문항 수', 비율 지표는 문항 수만."""
    v = values(grades, metric)
    if not v:
        return "-"
    if all(x in (0, 1) for x in v):
        return f"{int(sum(v))}/{len(v)}"
    return f"{len(v)}문항"


def rate(grades: list[Grade], metric: str) -> str:
    ci = interval(grades, metric)
    if ci is None:
        return "-"
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def diff(base: list[Grade], new: list[Grade], metric: str) -> str:
    """같은 문항끼리 짝지은 차이(new − base)와 95% 구간."""
    a, b = paired_values(base, new, metric)
    if not a:
        return "-"
    d = paired_diff_ci(a, b)
    return f"{d.mean:+.2f} [{d.low:+.2f}, {d.high:+.2f}]"


# ---- 실행 기록: 5장 답 기록 + 채점 결과·이유

def judge_info(judge: Judge) -> dict:
    return {"judge_model": judge.llm.model,
            "judge_prompt": judge.version,
            "judge_prompt_hash": judge.prompt_hash()}


def grade_record(grade: Grade) -> dict:
    return {
        "id": grade.id, "verdict": grade.verdict, "reason": grade.reason,
        "claims": [{"text": c.text, "supported": c.supported,
                    "reason": c.reason} for c in grade.claims],
        "cites": [{"text": c.text, "supported": c.supported,
                   "reason": c.reason} for c in grade.cites],
        "cite_rule": grade.cite_rule,
    }


def make_judge_run(setup: Setup, name: str, rows: list[Row],
                   grades: list[Grade], judge: Judge) -> dict:
    prompt = "v0" if rows[0].answer is None else FINAL
    run = make_answer_run(setup, name, rows, prompt, None)
    run["config"] |= {"answer_model": ANSWER_MODEL} | judge_info(judge)
    run["answer_summary"] = {}
    for metric in METRIC_NAMES:
        ci = interval(grades, metric)
        if ci is not None:
            run["answer_summary"][metric] = {
                "mean": ci.mean, "low": ci.low, "high": ci.high,
                "n": len(values(grades, metric))}
    by_id = {g.id: grade_record(g) for g in grades}
    for record in run["answers"]:
        record["grade"] = by_id[record["id"]]
    return run
