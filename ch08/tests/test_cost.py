import json

import pytest

from ragkit.cost import CostLog, estimate_usd, load_prices
from ragkit.llm import Usage


def test_prices_file_has_book_models():
    prices = load_prices()
    for model in ["gemini-3.5-flash-lite", "gemini-3.8-flash",
                  "gemini-embedding-2"]:
        assert {"input", "output"} <= prices[model].keys()


def test_estimate_usd_per_million_tokens():
    prices = {"m": {"input": 0.30, "output": 2.50}}
    usd = estimate_usd("m", Usage(1_000_000, 1_000_000), prices)
    assert usd == pytest.approx(2.80)


def test_unknown_tokens_count_as_zero():
    prices = {"m": {"input": 1.0, "output": 1.0}}
    assert estimate_usd("m", Usage(None, None), prices) == 0


def test_unknown_model_is_an_error():
    with pytest.raises(ValueError, match="가격표"):
        estimate_usd("없는-모델", Usage(1, 1), {})


def test_cached_call_costs_nothing(tmp_path):
    log = CostLog(tmp_path / "costs.jsonl")
    model = "gemini-3.5-flash-lite"
    log.add("generate", model, Usage(100, 100), cached=False, seconds=1)
    log.add("generate", model, Usage(100, 100), cached=True, seconds=0)
    s = log.summary()
    assert s["api_calls"] == 1 and s["cache_hits"] == 1
    assert s["usd"] == pytest.approx((100 * 0.30 + 100 * 2.50) / 1e6)
    lines = (tmp_path / "costs.jsonl").read_text("utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["cached"] is True
