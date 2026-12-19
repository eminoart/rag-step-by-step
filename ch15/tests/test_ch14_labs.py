"""14장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요).

1단계: 조문 청크·토큰(cache/ch14-tokens.json), 평가 세트 초안
law-v1-draft(cache/ch14-synth.jsonl·ch14-embed.jsonl.gz), 1차 검토 집계,
다중 홉 2차 추가 묶음(cache/ch14-synth2.jsonl), 동결(사본에서만).
2단계: 그래프(ch14-concepts), 칸 재생(ch14-answers·ch14-latency),
판정(ch14-judge), 실패 장면, f125(7·8장 캐시).
"""

import csv

import pytest

from ragkit.eval.evalset import load_evalset
from ragkit.eval.review_sheet import read_review
from ragkit.labs import (
    f125_graph, freeze_law, graph_fail, graph_runs, graph_verdict,
    law_chunks, law_graph, law_review_stats, make_law_evalset,
    make_law_extra,
)

from test_ch04_labs import ROOT, SKIP, copy_project, run

SHEET = "evalsets/review/law-v1-review.csv"
NEW_SHEET = "evalsets/review/law-v1-review-new.csv"
GRAPH_SHEET = "evalsets/review/law-graph-review.csv"


@pytest.fixture
def project(monkeypatch, tmp_path):
    """4장 project와 같되 14장 법령·캐시까지 옮긴다."""
    copy_project(ROOT, tmp_path, ignore=SKIP)
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def test_law_chunks_counts_and_tokens(project, capsys, monkeypatch):
    out = run(law_chunks, capsys, monkeypatch)
    assert "| 근로기준법 | 2026-10-02 | 128 | 5 | 138 | 36,842 | " \
        "22,702 |" in out
    assert "| 묶음 전체 | - | 223 | 13 | 235 | 65,523 | 40,776 |" in out
    assert "800자를 넘는 조문 12개만 항 단위로 나눔" in out
    assert "첨부 별표 11개, 서식 23개" in out
    assert "count_tokens 새 호출 0회" in out


def test_law_chunks_without_token_cache(project, capsys, monkeypatch):
    (project / "cache/ch14-tokens.json").unlink()
    out = run(law_chunks, capsys, monkeypatch)
    assert "| 묶음 전체 | - | 223 | 13 | 235 | 65,523 | 키 없음 |" in out


def test_make_law_evalset_replays_same_draft(project, capsys,
                                             monkeypatch):
    before = load_evalset("law-v1-draft")[1]["file_hash"]
    sheet = (project / SHEET).read_bytes()
    out = run(make_law_evalset, capsys, monkeypatch)
    assert "[① 시작 조문] 일 155개" in out
    assert "[⑤ 고르기] 60문항(다중 홉 30, 단일 홉 21, 답 없음 9)" in out
    assert "API 0회" in out
    assert load_evalset("law-v1-draft")[1]["file_hash"] == before
    # 판정이 든 시트는 그대로 두고 빈 시트를 -new로
    assert "이미 검토한 시트가 있어" in out
    assert (project / SHEET).read_bytes() == sheet
    new = read_review(project / NEW_SHEET)
    assert len(new) == 80 and not any(r["판정"] for r in new)


def test_review_stats_first_round(project, capsys, monkeypatch):
    out = run(law_review_stats, capsys, monkeypatch)
    assert "다중 홉으로 만든 40문항(본 30 + 예비 10)" in out
    assert "단일 홉으로 바뀜 25 (62.5%), 버림 1, 다중 홉으로 남음 14" in out


def test_make_law_extra_replays_and_keeps_verdicts(project, capsys,
                                                   monkeypatch):
    sheet = (project / SHEET).read_bytes()
    out = run(make_law_extra, capsys, monkeypatch)
    assert "[④ 거르기] 통과 37 / 60" in out
    assert "[⑤ 추가 묶음] 30문항" in out
    assert "API 0회" in out
    assert (project / SHEET).read_bytes() == sheet
    rows = read_review(project / SHEET)
    assert [sum(r["묶음"] == g for r in rows)
            for g in ("본", "예비", "추가")] == [60, 20, 30]
    assert all(r["나뉨"] for r in rows if r["묶음"] == "추가")


def set_verdicts(path, verdicts: dict) -> None:
    rows = read_review(path)
    for r in rows:
        r["판정"] = verdicts.get(r["id"], r["판정"])
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unfreeze(project) -> str:
    """사본에서 동결본을 치운다(다시 동결해 보려고). 원래 해시를 돌려줌."""
    before = load_evalset("law-v1")[1]["file_hash"]
    for name in ("law-v1.jsonl", "law-v1.meta.json"):
        (project / "evalsets" / name).unlink()
    return before


def extra_ids(path) -> list[str]:
    return [r["id"] for r in read_review(path) if r["묶음"] == "추가"]


def test_freeze_reproduces_frozen_law_v1(project, capsys, monkeypatch):
    before = unfreeze(project)
    out = run(freeze_law, capsys, monkeypatch, "--reviewer", "테스트")
    assert "[동결] 77문항(다중 홉 28, 단일 홉 40, 답 없음 9)" in out
    assert "다중 홉 덧붙임(추가) 14" in out
    assert load_evalset("law-v1")[1]["file_hash"] == before


def test_freeze_with_first_round_only(project, capsys, monkeypatch):
    unfreeze(project)
    set_verdicts(project / SHEET,
                 {i: "" for i in extra_ids(project / SHEET)})
    out = run(freeze_law, capsys, monkeypatch, "--reviewer", "테스트")
    assert "[동결] 63문항(다중 홉 14, 단일 홉 40, 답 없음 9)" in out
    assert "[주의] 다중 홉 14개 < 목표 25개" in out
    assert load_evalset("law-v1")[1]["status"] == "frozen"


def test_freeze_appends_judged_extra(project, capsys, monkeypatch):
    unfreeze(project)
    extra = extra_ids(project / SHEET)
    verdicts = {i: "" for i in extra} | {i: "유지" for i in extra[:11]}
    set_verdicts(project / SHEET, verdicts)
    out = run(freeze_law, capsys, monkeypatch, "--reviewer", "테스트")
    assert "다중 홉 덧붙임(추가) 11" in out
    assert "(다중 홉 25, 단일 홉 40, 답 없음 9)" in out
    assert "[주의]" not in out


def test_freeze_stops_on_blank_verdict(project, capsys, monkeypatch):
    unfreeze(project)
    set_verdicts(project / SHEET, {"l003": ""})
    with pytest.raises(SystemExit) as e:
        run(freeze_law, capsys, monkeypatch, "--reviewer", "테스트")
    assert "판정이 빠졌거나 틀렸습니다(1개): l003" in str(e.value)


# ---- 2단계: 그래프·칸·판정

def test_law_graph_counts_links_and_sheet(project, capsys, monkeypatch):
    sheet = (project / GRAPH_SHEET).read_bytes()
    out = run(law_graph, capsys, monkeypatch)
    assert "간선 327(참조 219, 위임 101, 준용 7), 조문 짝 325" in out
    assert "근거 조문 짝 34개: 1홉 28(82%), 2홉 안 30(88%)" in out
    assert "gemini-3.5-flash-lite 223회(조문마다 한 번)" in out
    assert "[검토 시트] evalsets/review/law-graph-review.csv(.md)" in out
    assert "자동 확인: 문구가 원문에 있음 규칙 50/50, LLM 40/50" in out
    assert "규칙 간선 정밀도 39/50" in out
    assert "API 0회" in out
    assert (project / GRAPH_SHEET).read_bytes() == sheet
    assert not (project / GRAPH_SHEET.replace(".csv", "-new.csv")).exists()


def test_law_graph_writes_new_sheet_only_when_rows_differ(
        project, capsys, monkeypatch):
    path = project / GRAPH_SHEET
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    rows[0]["대상"] = "법:1"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out = run(law_graph, capsys, monkeypatch)
    assert "law-graph-review-new.csv(.md)" in out
    assert (project / GRAPH_SHEET.replace(".csv", "-new.csv")).exists()


def test_graph_runs_replays_record(project, capsys, monkeypatch):
    out = run(graph_runs, capsys, monkeypatch)
    assert "77문항 × 6칸 × 1번 = 462줄" in out
    assert "| 그래프 2홉 | 17.7 | 7,009 |" in out
    assert "API 0회" in out


def test_graph_runs_without_record(project, capsys, monkeypatch):
    (project / "cache/ch14-latency.jsonl").unlink()
    with pytest.raises(SystemExit) as e:
        run(graph_runs, capsys, monkeypatch)
    assert "지연 기록이 모자랍니다" in str(e.value)


def test_graph_verdict(project, capsys, monkeypatch):
    out = run(graph_verdict, capsys, monkeypatch)
    assert "| 그래프 1홉 | +0.11 [-0.07, +0.29] |" in out
    assert "→ 4부 기본: 그래프는 기본에 넣지 않는다" in out
    assert "API 0회" in out


def test_graph_fail_scene_and_handover(project, capsys, monkeypatch):
    out = run(graph_fail, capsys, monkeypatch)
    assert "밀려난 근거 영:6: 기준선 4위" in out
    assert "시작 3개 밖, 간선 0개라 넓히기로 못 돌아옴" in out
    assert "[15장으로] 그래프 칸 4개 모두 정답성 0인 다중 홉 5/28" in out
    assert "API 0회" in out


def test_f125_graph(project, capsys, monkeypatch):
    out = run(f125_graph, capsys, monkeypatch)
    assert "그래프의 spc-05:6 → ter-02:11" in out
    assert "[그래프 2홉 + 고침] 청크 3개" in out
    assert "API 0회" in out
