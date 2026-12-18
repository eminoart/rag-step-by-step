"""실행 기록과 점수표(4장)."""

import json

from ragkit.eval.bootstrap import bootstrap_ci
from ragkit.eval.report import (
    METRICS, compare_table, group_table, load_run, make_run, previous_run,
    save_run, score_table,
)

EVALSET = {"name": "t-v1", "status": "frozen", "file_hash": "abc",
           "counts": {"items": 3, "unanswerable": 0}}
CONFIG = {"model": "m", "dim": 3, "chunk_size": 500, "chunk_overlap": 100,
          "min_cover": 0.5}


def rows(values: list[float]) -> list[dict]:
    return [{"id": f"q{n}", "type": "사실", "style": "real", "source": "x",
             "ranked": [], "scores": {m: v for m in METRICS}}
            for n, v in enumerate(values)]


def test_save_and_load(tmp_path):
    run = make_run("v0", rows([1, 0, 1]), EVALSET, CONFIG)
    path = save_run(run, tmp_path)
    assert path.parent.name == "t-v1"
    assert path.name == f"{run['date']}-v0.json"
    assert load_run(path)["summary"]["recall@5"]["mean"] == 2 / 3
    table = score_table(run)
    assert "| Recall@5 | 0.67 [" in table
    # 대표 지표 MRR@10·Hit@1이 맨 위(결정 day4-9)
    assert table.splitlines()[2].startswith("| MRR@10 |")
    assert table.splitlines()[3].startswith("| Hit@1 |")


def test_previous_run(tmp_path):
    first = make_run("a", rows([1, 0, 1]), EVALSET, CONFIG)
    second = make_run("b", rows([1, 1, 1]), EVALSET, CONFIG)
    first["created_at"] = "2026-12-10T00:00:00+00:00"
    second["created_at"] = "2026-12-10T01:00:00+00:00"
    save_run(first, tmp_path)
    path = save_run(second, tmp_path)
    assert previous_run(path).name.endswith("-a.json")
    assert previous_run(path.with_name(f"{first['date']}-a.json")) is None


def test_compare_same_and_other_evalset():
    a = make_run("a", rows([1, 0, 1]), EVALSET, CONFIG)
    b = make_run("b", rows([1, 1, 1]), EVALSET, CONFIG)
    table = compare_table(a, b)
    assert "| Recall@5 | 0.67 | 1.00 | +0.333 [" in table
    other = json.loads(json.dumps(b))
    other["evalset"]["name"] = "t-v2"
    assert compare_table(a, other).startswith("[경고] 평가 세트가 다릅니다")
    other["evalset"] = dict(EVALSET, file_hash="changed")
    assert "[경고]" in compare_table(a, other)  # 같은 이름이라도 고쳐졌으면


def test_summary_keeps_unrounded_ci():
    """반올림은 찍을 때 한 번만: 구간 끝이 명령마다 달라지지 않게."""
    values = [1, 0.5, 0.25, 1, 0, 0.3333, 1, 1, 0.5, 1]
    run = make_run("v0", rows(values), EVALSET, CONFIG)
    ci = bootstrap_ci(values)
    saved = run["summary"]["mrr@10"]
    assert (saved["mean"], saved["low"], saved["high"]) == (
        ci.mean, ci.low, ci.high)
    assert (f"| MRR@10 | {ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}] |"
            in score_table(run))


def test_group_table_shows_main_metrics():
    run = make_run("v0", rows([1, 0, 1]), EVALSET, CONFIG)
    table = group_table(run, "type")
    assert table.splitlines()[0] == (
        "| 유형 | 문항 | MRR@10 [95% 구간] | Hit@1 [95% 구간] | "
        "Recall@5 [95% 구간] |")
    assert table.splitlines()[2].startswith("| 사실 | 3 | 0.67 [")
