"""9장 단위 테스트: 리랭커 캐시, LLM 순위 읽기, 판정 규칙(키·모델 없이)."""

import json
from types import SimpleNamespace

import pytest

from ragkit.cost import CostLog
from ragkit.labs import rerank_runs
from ragkit.labs.rerank_runs import BUDGET, Cell, choose_reranker
from ragkit.llm import Generation, Usage
from ragkit.llm_rank import LLMRanker, build_prompt, parse_order
from ragkit.rerank import SMALL, Reranker


class FakeEncoder:
    """CrossEncoder.predict 흉내: 글 길이를 점수로 준다."""

    def __init__(self):
        self.calls = 0

    def predict(self, pairs, **kwargs):
        self.calls += 1
        return [float(len(text)) for _, text in pairs]


def chunks(*texts):
    return [SimpleNamespace(text=t) for t in texts]


def test_rerank_orders_by_cross_score(tmp_path):
    ranker = Reranker(SMALL, tmp_path / "r.jsonl")
    ranker.encoder = FakeEncoder()
    docs = chunks("a", "ccc", "bb")
    new, scored = ranker.rerank("질문", [(0, 0.9), (1, 0.5), (2, 0.1)],
                                docs)
    assert [n for n, _ in new] == [1, 2, 0]
    assert scored.scores == [1.0, 3.0, 2.0]  # 후보 차례대로
    assert scored.seconds >= 0


def test_rerank_ties_keep_candidate_order(tmp_path):
    ranker = Reranker(SMALL, tmp_path / "r.jsonl")
    ranker.encoder = FakeEncoder()
    new, _ = ranker.rerank("질문", [(5, 1.0), (3, 0.5)], chunks(
        "", "", "", "aa", "", "bb"))
    assert [n for n, _ in new] == [5, 3]  # 점수가 같으면 원래 차례


def test_rerank_cache_replays_without_model(tmp_path):
    path = tmp_path / "r.jsonl"
    first = Reranker(SMALL, path)
    first.encoder = FakeEncoder()
    a = first.score("질문", ["x", "yy"])
    record = json.loads(path.read_text("utf-8"))
    assert record["revision"] == SMALL.revision
    assert record["seconds"] == a.seconds
    again = Reranker(SMALL, path)  # 모델(encoder) 없이
    assert again.score("질문", ["x", "yy"]) == a
    assert again.calls == 0


def test_live_measures_again_and_does_not_save(tmp_path):
    path = tmp_path / "r.jsonl"
    saved = Reranker(SMALL, path)
    saved.encoder = FakeEncoder()
    saved.score("질문", ["x"])
    live = Reranker(SMALL, path, live=True)
    live.encoder = FakeEncoder()
    live.score("질문", ["x"])
    assert live.calls == 1
    assert len(path.read_text("utf-8").splitlines()) == 1


def test_cache_key_changes_with_texts(tmp_path):
    ranker = Reranker(SMALL, tmp_path / "r.jsonl")
    assert ranker.key("q", ["a", "b"]) != ranker.key("q", ["b", "a"])


@pytest.mark.parametrize("text, order, status", [
    ('{"order": [2, 3, 1]}', [1, 2, 0], "모두"),
    ('{"order": [3]}', [2, 0, 1], "일부"),  # 나머지는 원래 차례로
    ('{"order": [3, 3, 9, 1]}', [2, 0, 1], "일부"),  # 겹침·범위 밖
    ('{"order": []}', [0, 1, 2], "일부"),
    ("순위: 3, 1, 2", [0, 1, 2], "깨짐"),
    ('{"rank": [1, 2, 3]}', [0, 1, 2], "깨짐"),
    ('{"order": "3,1,2"}', [0, 1, 2], "깨짐"),
])
def test_parse_order(text, order, status):
    assert parse_order(text, 3) == (order, status)


def test_prompt_numbers_every_candidate():
    prompt = build_prompt("한도는?", ["가", "나"])
    assert "[1] 가" in prompt and "[2] 나" in prompt
    assert "1~2 번호" in prompt


class FakeGemini:
    model = "gemini-3.5-flash-lite"  # 가격표에 있는 이름

    def __init__(self, reply):
        self.gen_config = {"response_mime_type": "application/json"}
        self.reply = reply
        self.calls = 0

    def generate(self, prompt, *, system=None):
        self.calls += 1
        return Generation(self.reply, self.model, Usage(1000, 10), "STOP",
                          "fake-001")


def test_llm_ranker_caches_and_counts_cost(tmp_path):
    path = tmp_path / "l.jsonl"
    fake = FakeGemini('{"order": [2, 1]}')
    log = CostLog()
    ranker = LLMRanker(log, path, fake)
    new, info = ranker.rerank("질문", [(7, 0.3), (4, 0.2)],
                              {7: SimpleNamespace(text="가"),
                               4: SimpleNamespace(text="나")})
    assert [n for n, _ in new] == [4, 7]
    assert info.status == "모두" and info.usage == Usage(1000, 10)
    again = LLMRanker(CostLog(), path, FakeGemini("무시됨"))
    assert again.rank("질문", ["가", "나"]).order == [1, 0]
    assert again.llm.calls == 0
    assert log.summary()["api_calls"] == 1
    assert log.summary()["usd"] == pytest.approx(
        (1000 * 0.30 + 10 * 2.50) / 1_000_000)


def test_llm_ranker_does_not_cache_cut_answer(tmp_path):
    path = tmp_path / "l.jsonl"
    fake = FakeGemini('{"order": [1')
    fake.generate = lambda prompt, system=None: Generation(
        '{"order": [1', fake.model, Usage(5, 5), "MAX_TOKENS", "fake")
    info = LLMRanker(CostLog(), path, fake).rank("q", ["a", "b"])
    assert info.status == "깨짐" and info.order == [0, 1]
    assert not path.exists()


def cell(seconds):
    return Cell(SimpleNamespace(recipe=SimpleNamespace(name="x")),
                seconds, "cpu")


def test_latency_percentiles():
    c = cell([0.1] * 19 + [2.0])
    assert c.p50 == pytest.approx(0.1)
    assert c.p95 > 0.1


def test_choose_reranker_takes_fastest_passing(monkeypatch):
    slow, fast, failed = cell([0.9]), cell([0.3]), cell([0.1])
    verdict = {id(slow): True, id(fast): True, id(failed): False}
    monkeypatch.setattr(rerank_runs, "passes",
                        lambda base, c: (verdict[id(c)], {}))
    assert choose_reranker(None, [slow, fast, failed]) is fast
    assert choose_reranker(None, [failed]) is None


def test_passes_needs_both_intervals_and_budget(monkeypatch):
    up = SimpleNamespace(low=0.01)
    down = SimpleNamespace(low=-0.01)
    cis = {"hit@1": up, "mrr@10": up}
    monkeypatch.setattr(rerank_runs, "paired_ci",
                        lambda base, run, m: cis[m])
    assert rerank_runs.passes(None, cell([BUDGET]))[0]
    assert not rerank_runs.passes(None, cell([BUDGET + 0.01]))[0]
    cis["mrr@10"] = down
    assert not rerank_runs.passes(None, cell([0.1]))[0]
