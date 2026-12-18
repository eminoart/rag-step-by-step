"""15장 단위 테스트: 긴 문맥 묶음, 에이전트 루프·멈춤 조건·도구·캐시.
네트워크·키가 필요 없다(가짜 모델·가짜 클라이언트).
"""

import json
from pathlib import Path

import networkx as nx
import pytest
from google.genai import types

from ragkit import agent
from ragkit.agent import AgentModel, Toolbox, run_agent
from ragkit.chunk import Chunk
from ragkit.cost import CostLog
from ragkit.labs import ch15_rules as rules
from ragkit.labs.ch15_cells import Remeasure
from ragkit.law import read_laws
from ragkit.llm import Usage
from ragkit.longctx import law_articles, reorder
from ragkit.pipeline import Hit

ROOT = Path(__file__).parents[1]
TOOLS = (rules.SEARCH, rules.ARTICLE)


# ---- 긴 문맥 묶음

def test_law_articles_order_and_whole_articles():
    _, docs = read_laws(ROOT / "data/law-kr")
    hits = law_articles(docs)
    ids = [h.chunk.doc_id for h in hits]
    assert len(ids) == len(set(ids)) == 223
    assert ids[0] == "법:1" and ids[-1].startswith("규칙:")
    levels = [i.split(":")[0] for i in ids]
    assert levels == sorted(levels, key=rules.LEVEL_ORDER.index)
    assert ids.index("법:43") < ids.index("법:43의2") < ids.index("법:44")
    long = next(h for h in hits if h.chunk.doc_id == "법:60").chunk
    assert long.start == 0 and len(long.text) > 800  # 항으로 안 나눔
    moved = reorder(hits, rules.place(ids, "법:60", "가운데"))
    assert moved[111].chunk.doc_id == "법:60" and len(moved) == 223


# ---- 가짜 모델과 도구

def call(name, n, **args):
    return types.FunctionCall(name=name, args=args, id=f"c{n}")


def answer_json(citations=(1,), refused=False) -> str:
    sentences = [] if refused else [
        {"text": "15일의 유급휴가를 주어야 합니다.",
         "citations": list(citations)}]
    return json.dumps({"sentences": sentences, "refused": refused},
                      ensure_ascii=False)


class Script:
    """정해 둔 응답을 차례로 돌려주는 모델."""

    def __init__(self, replies, tokens=1000):
        self.replies = list(replies)
        self.tokens = tokens
        self.finals = []

    def step(self, contents, tools, *, final, run, attempt=0):
        self.finals.append(final)
        item = self.replies.pop(0)
        usage = Usage(self.tokens, 10)
        if isinstance(item, str):
            content = types.Content(role="model",
                                    parts=[types.Part(text=item)])
            return agent.Reply(content, [], item, usage)
        content = types.Content(role="model", parts=[
            types.Part(function_call=c) for c in item])
        return agent.Reply(content, list(item), "", usage)


def chunk(doc, start=0, text="15일의 유급휴가를 주어야 한다."):
    return Chunk(doc, start, start + len(text), text, {})


def box(graph=None):
    found = [Hit(chunk("법:60"), 0.9), Hit(chunk("영:30"), 0.8)]
    articles = {"법:60": Hit(chunk("법:60", 0, "① 15일의 유급휴가를 "
                                    "주어야 한다. ② 전문"), 0.0)}
    titles = {"법:60": "근로기준법 제60조", "영:30": "시행령 제30조"}
    return Toolbox(lambda q: found, articles, graph, titles)


def test_answers_after_search():
    model = Script([[call(rules.SEARCH, 1, query="연차")],
                    answer_json([1])])
    r = run_agent(model, box(), "연차는 며칠?", TOOLS)
    assert r.stop == rules.ANSWERED
    assert (r.model_calls, r.tool_calls, r.input_tokens) == (2, 1, 2000)
    assert r.steps[0].seen == ["법:60", "영:30"]
    assert r.answer.citations() == [1] and not r.answer.refused
    assert model.finals == [False, False]


def test_repeat_warns_then_stops_and_forces_answer():
    model = Script([[call(rules.SEARCH, 1, query="연차 일수")],
                    [call(rules.SEARCH, 2, query=" 연차  일수?")],
                    [call(rules.SEARCH, 3, query="연차 일수")],
                    answer_json([1])])
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.stop == rules.REPEATED
    assert [s.note for s in r.steps] == ["", "되풀이 경고", "되풀이 멈춤"]
    assert r.tool_calls == 3 and r.model_calls == 4
    assert model.finals == [False, False, False, True]


def test_tool_limit_then_final_answer_is_seventh_call():
    replies = [[call(rules.SEARCH, n, query=f"검색 {n}")]
               for n in range(6)] + [answer_json([2])]
    model = Script(replies)
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.stop == rules.TOOL_LIMIT
    assert (r.tool_calls, r.model_calls) == (6, 7)
    assert model.finals[-1] is True
    assert r.answer.citations() == [2]


def test_parallel_calls_capped():
    many = [call(rules.ARTICLE, n, id="법:60") for n in range(8)]
    model = Script([many, answer_json([1])])
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.tool_calls == 6 and r.stop == rules.TOOL_LIMIT
    assert [s.note for s in r.steps[-2:]] == ["상한", "상한"]
    assert len(r.context) == 1  # 같은 조문은 번호 하나


def test_token_limit():
    model = Script([[call(rules.SEARCH, 1, query="a")],
                    [call(rules.SEARCH, 2, query="b")],
                    answer_json([1])], tokens=20_000)
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.stop == rules.TOKEN_LIMIT and r.input_tokens == 60_000
    assert model.finals == [False, False, True]


def test_bad_citation_retries_once_then_check():
    model = Script([[call(rules.SEARCH, 1, query="연차")],
                    answer_json([9]), answer_json([9])])
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.answer.refused and r.answer.stage == "check"
    assert r.answer.retries == 1 and model.finals == [False, False, True]


def test_refusal_without_tools():
    model = Script([answer_json(refused=True)])
    r = run_agent(model, box(), "질문", TOOLS)
    assert r.answer.refused and r.answer.stage == "llm"
    assert r.tool_calls == 0 and r.stop == rules.ANSWERED


def test_toolbox_numbers_and_messages():
    b = box()
    first, _ = b.run_search("연차")
    again, _ = b.run_search("연차")
    assert first.startswith("[1] 법:60 근로기준법 제60조\n")
    assert "[1] 법:60 (앞에서 이미 받음)" in again and len(b.context) == 2
    text, seen = b.run_article("법:999")
    assert seen == [] and "없는 조문 id" in text
    text, seen = b.run_article(" 법:60 ")
    assert text.startswith("[3] 법:60") and seen == ["법:60"]


def test_neighbors_only_reference_and_delegation():
    g = nx.DiGraph()
    g.add_edge("영:30", "법:60", kinds=["위임"])
    g.add_edge("법:60", "법:61", kinds=["준용"])
    g.add_edge("법:62", "법:60", kinds=["참조"])
    out = box(g).run_neighbors("법:60")
    assert out.splitlines() == ["영:30 → 법:60 (위임)",
                                "법:62 → 법:60 (참조)"]
    assert "없는 조문" in box(g).run_neighbors("법:1")


def test_neighbors_tool_missing_in_plain_agent():
    model = Script([[call(rules.NEIGHBORS, 1, id="법:60")],
                    answer_json(refused=True)])
    r = run_agent(model, box(None), "질문", TOOLS)
    assert r.steps[0].note == "없는 도구"


# ---- 모델 캐시(가짜 클라이언트)

class FakeClient:
    def __init__(self):
        self.calls = 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        part = types.Part(function_call=types.FunctionCall(
            name="search_law", args={"query": "연차"}, id="x1"),
            thought_signature=b"\x01\x02")
        return types.GenerateContentResponse(
            candidates=[types.Candidate(
                content=types.Content(role="model", parts=[part]),
                finish_reason="STOP")],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=500, candidates_token_count=20,
                cached_content_token_count=128))


def test_agent_model_cache_round_trip(tmp_path):
    client = FakeClient()
    path = tmp_path / "agent.jsonl"
    log = CostLog()
    model = AgentModel(path, log, client)
    contents = [agent.first_message("질문", TOOLS)]
    a = model.step(contents, TOOLS, final=False, run=0)
    b = AgentModel(path, log, client).step(contents, TOOLS, final=False,
                                           run=0)
    assert client.calls == 1
    assert a.calls[0].name == b.calls[0].name == "search_law"
    assert b.content.parts[0].thought_signature == b"\x01\x02"
    assert b.usage == Usage(500, 20, 128)
    model.step(contents, TOOLS, final=False, run=1)  # 바퀴가 다르면 새로
    assert client.calls == 2
    assert [e.cached for e in log.entries] == [False, True, False]
    assert log.entries[0].cached_tokens == 128


def test_final_config_turns_tools_off():
    on = agent.tool_config(TOOLS, final=False)
    off = agent.tool_config(TOOLS, final=True)
    assert on.tool_config is None
    assert off.tool_config.function_calling_config.mode == "NONE"
    assert on.automatic_function_calling.disable is True
    names = [d.name for d in off.tools[0].function_declarations]
    assert names == list(TOOLS)


# ---- 지연 재기용 캐시

def test_remeasure_calls_again_but_saves_once(fake_llm, tmp_path):
    path = tmp_path / "embed.jsonl"
    first = Remeasure(fake_llm, path, CostLog())
    first.embed(["연차"], task="query")
    again = Remeasure(fake_llm, path, CostLog())
    again.embed(["연차"], task="query")
    assert fake_llm.embed_calls == 2
    assert len(path.read_text("utf-8").splitlines()) == 1


@pytest.mark.parametrize("name", rules.NEW_CELLS)
def test_new_cells_have_trace_config(name):
    from ragkit.labs.ch15_cells import CELL, new_config
    assert len(new_config(CELL[name])) == 12


def test_error_traces_are_measured_again():
    from ragkit.eval.evalset import EvalItem
    from ragkit.labs.ch15_cells import traced_count
    from ragkit.obs import question_hash
    item = EvalItem("x", "연차?", "15일", [], True, {})
    q = question_hash(item.question)
    rows = [{"q_sha": q, "config": "c", "status": "error"},
            {"q_sha": q, "config": "c", "status": "answered"},
            {"q_sha": q, "config": "d", "status": "answered"}]
    assert traced_count(rows, item, "c") == 1
