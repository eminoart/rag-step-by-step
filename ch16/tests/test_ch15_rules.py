"""15장 판정 규칙(결과 전에 고정)이 가짜 숫자로 기대대로 움직이는지.
네트워크·키가 필요 없다.
"""

import inspect
import json
from pathlib import Path

from ragkit.labs import ch15_rules as rules
from ragkit.labs import graph_rules

ROOT = Path(__file__).parents[1]


def cand(name=rules.AGENT, low=0.01, high=0.0, p95=1500.0, usd=0.0010):
    return rules.Candidate(name, low, high, p95, usd, 900.0, 0.0006)


def condition_text(module) -> str:
    """docstring에서 ①부터 ③ 끝 문장까지."""
    doc = inspect.getdoc(module)
    start = doc.index("① 다중 홉")
    end = doc.index("(10장과 같은 방식)") + len("(10장과 같은 방식)")
    return doc[start:end]


# ---- ①②③은 14장과 같다(결정 3)

def test_conditions_are_ch14_conditions():
    assert rules.checks is graph_rules.checks
    assert rules.passes is graph_rules.passes
    assert rules.Candidate is graph_rules.Candidate
    assert condition_text(rules) == condition_text(graph_rules)
    assert rules.LATENCY_ADD_MAX_MS == 1000.0
    assert rules.COST_RATIO_MAX == 2.0
    assert (rules.N_RESAMPLES, rules.SEED) == (1000, 0)


def test_cells_fixed():
    assert [c.name for c in rules.CELLS] == [
        "긴 문맥", "기본 RAG", "그래프 1홉", "에이전트", "에이전트 + 그래프"]
    assert rules.CANDIDATES == ("긴 문맥", "에이전트", "에이전트 + 그래프")
    replay = {c.name: c.replay for c in rules.CELLS if c.replay}
    assert replay == {"기본 RAG": "벡터", "그래프 1홉": "그래프 1홉"}
    tools = {c.name: c.tools for c in rules.CELLS}
    assert tools["에이전트"] == ("search_law", "get_article")
    assert tools["에이전트 + 그래프"] == (
        "search_law", "get_article", "law_neighbors")
    assert tools["긴 문맥"] == ()
    assert rules.NEIGHBOR_EDGES == ("참조", "위임")
    assert rules.K == 5
    assert rules.MODEL == "gemini-3.5-flash-lite"


def test_other_values_fixed():
    assert (rules.MAX_TOOL_CALLS, rules.MAX_MODEL_CALLS,
            rules.MAX_INPUT_TOKENS) == (6, 7, 30_000)
    assert (rules.RUNS, rules.SCORED_RUN, rules.CH14_RUNS) == (3, 0, 1)
    assert rules.LEVEL_ORDER == ("법", "영", "규칙")
    assert rules.PROMPT_ORDER == ("법령 전문", "지시", "질문")
    assert rules.POSITIONS == ("맨 앞", "가운데", "맨 끝")
    assert (rules.POSITION_ITEMS, rules.POSITION_ITEMS_SMALL) == (40, 20)
    assert rules.HANDOFF == ("l061", "l062", "l008", "l027", "a015")
    assert rules.BUDGET_USD == 10.0


def test_ch14_graph_verdict_copied():
    graph = cand(rules.GRAPH, low=-0.07, high=0.15, p95=1279.0,
                 usd=0.0011)
    assert rules.checks(graph) == rules.CH14_GRAPH_CHECKS
    assert rules.label(graph) == "보고만"  # 후보가 아니다


# ---- 판정 표시와 고르기

def test_labels():
    assert rules.label(cand()) == "넘음"
    assert rules.label(cand(low=0.0)) == "못 넘음"
    assert rules.label(cand(high=-0.01)) == "못 넘음"
    score_only = "점수는 넘음, 비용으로 기본에 넣지 않음"
    assert rules.label(cand(usd=0.013)) == score_only  # 비용 21배
    assert rules.label(cand(p95=1901.0)) == score_only  # 추가 1,001ms
    # ①에서 떨어지면 ③과 상관없이 못 넘음
    assert rules.label(cand(low=-0.1, usd=0.013)) == "못 넘음"
    assert rules.label(cand(rules.BASELINE)) == "보고만"


def test_choose_cheapest_passing_or_keep_baseline():
    a = cand(rules.LONG, usd=0.0011)
    b = cand(rules.AGENT_GRAPH, usd=0.0009)
    assert rules.choose([a, b]) == rules.AGENT_GRAPH
    # 점수만 넘은 칸은 고르지 않는다
    assert rules.choose([cand(usd=0.013)]) == rules.KEEP_BASELINE
    assert rules.choose([cand(low=-0.1)]) == rules.KEEP_BASELINE
    # 재생 칸은 넘어도 고르지 않는다
    assert rules.choose([cand(rules.GRAPH)]) == rules.KEEP_BASELINE
    assert rules.KEEP_BASELINE == "4부 기본은 기본 RAG 그대로"


def test_verdict_cost_is_list_price():
    assert rules.COST_BASIS == "정가"
    # 4만 토큰 중 3만 9천이 캐시에 찍혀도 판정 값은 정가 그대로
    assert rules.input_usd(40_000, 39_000) == 40_000 * 0.30 / 1e6
    cached = rules.input_usd(40_000, 39_000, "캐시")  # 보고만
    assert abs(cached - (1_000 * 0.30 + 39_000 * 0.03) / 1e6) < 1e-12
    assert cached < rules.input_usd(40_000, 39_000)


def test_input_price_matches_price_table():
    import tomllib
    path = ROOT / "src/ragkit/prices.toml"
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    model = table["models"][rules.MODEL]
    assert model["input"] == rules.INPUT_USD


# ---- 에이전트 멈춤 조건

def test_normalize_and_repeat_count():
    assert rules.normalize_query("  연차휴가  \n 일수? ") == "연차휴가 일수"
    assert rules.normalize_query("ABC 수당") == "abc 수당"
    assert rules.repeat_count(["연차", "임금", "연차 "]) == 1
    assert rules.repeat_count(["연차", "연차", "임금", "연차"]) == 2
    assert rules.repeat_count(["연차", "임금"]) == 0


def test_stop_reason_order_and_limits():
    assert rules.stop_reason(0, 1, 2_000, 0) is None
    assert rules.stop_reason(5, 5, 29_999, 1) is None  # 경고만
    assert rules.stop_reason(6, 3, 0, 0) == rules.TOOL_LIMIT
    assert rules.stop_reason(2, 6, 0, 0) == rules.MODEL_LIMIT
    assert rules.stop_reason(2, 3, 30_000, 0) == rules.TOKEN_LIMIT
    assert rules.stop_reason(2, 3, 0, 2) == rules.REPEATED
    # 여러 까닭이 겹치면 되풀이를 먼저 적는다(실패 사례를 가르려고)
    assert rules.stop_reason(6, 6, 40_000, 2) == rules.REPEATED


def test_tools_to_run_caps_parallel_calls():
    assert rules.tools_to_run(0, 3) == 3
    assert rules.tools_to_run(4, 3) == 2
    assert rules.tools_to_run(6, 1) == 0


# ---- 위치 실험

def test_place_moves_only_target():
    order = [f"법:{n}" for n in range(1, 8)]  # 7개
    assert rules.place(order, "법:4", "맨 앞")[0] == "법:4"
    assert rules.place(order, "법:4", "맨 끝")[-1] == "법:4"
    middle = rules.place(order, "법:1", "가운데")
    assert middle.index("법:1") == 3  # 7개의 정가운데
    rest = [a for a in middle if a != "법:1"]
    assert rest == order[1:]
    assert len(rules.place(order, "법:7", "맨 앞")) == 7


def test_place_middle_of_223():
    order = [f"x{n}" for n in range(223)]
    assert rules.place(order, "x0", "가운데").index("x0") == 111


def test_position_items_are_single_hop_40():
    path = ROOT / "evalsets/law-v1.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    single = [r for r in rows
              if r["tags"]["type"] == "단일 홉" and r["answerable"]]
    assert len(single) == rules.POSITION_ITEMS
    assert all(len(r["tags"]["articles"]) == 1 for r in single)
    ids = {r["id"] for r in rows}
    assert set(rules.HANDOFF) <= ids


def test_seeded_subset_is_stable_and_ordered():
    ids = [f"q{n:02d}" for n in range(40)]
    first = rules.seeded_subset(ids, 20)
    assert first == rules.seeded_subset(ids, 20)
    assert len(first) == 20 and first == sorted(first)
    assert rules.seeded_subset(ids, 40) == ids


def test_position_size_shrinks_then_stops():
    # 한 번 $0.0140: 40문항 120번 $1.68, 20문항 60번 $0.84
    assert rules.position_size(7.0, 0.0140) == 40
    assert rules.position_size(9.0, 0.0140) == 20
    assert rules.position_size(9.5, 0.0140) == 0
