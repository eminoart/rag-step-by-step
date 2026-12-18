"""6장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요).

일치도는 Gemini 채점기 대 GPT 채점기(결정 14)를 cache/ch06-gpt.jsonl
에서 재생한다. 사람 라벨은 저자 A가 매긴 8건뿐이다.
"""

import csv
import json

from ragkit.eval.answer_metrics import NOT_APPLICABLE
from ragkit.eval.judge import Example
from ragkit.eval.labels import COLUMNS, Label, load_sample
from ragkit.labs import (
    agreement, grade, label_sheet, length_bias, ragas_box, scoreboard,
)
from ragkit.labs.answer_runs import prepare
from ragkit.labs.grading import (
    FINAL, correct_label, grade_row, make_gpt_judge, run_variant,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)

SHEET_A = "evalsets/review/policy-v1-judge-labels-A.csv"
SHEET_B = "evalsets/review/policy-v1-judge-labels-B.csv"


def test_grade_pass1_table(project, capsys, monkeypatch):
    out = run(grade, capsys, monkeypatch)
    assert ("| 정답성 | 43/50 = 0.86 [0.76, 0.96] | 43/50 = 0.86 "
            "[0.76, 0.96] | +0.00 [-0.10, +0.10] |") in out
    assert "| 답 없음 거절률 | 8/10 = 0.80 [0.50, 1.00] |" in out
    assert "사실표만 맞음: q01, q06, q08, c093" in out
    assert "q06 ③ 1부 최종(5장): 사실표 맞음 / 채점기 틀림" in out
    assert "[채점 실패] JSON을 두 번 못 읽은 채점 0회" in out
    assert "API 0회" in out


def test_grade_saves_reasons_and_prompt_hash(project, capsys, monkeypatch):
    run(grade, capsys, monkeypatch)
    path, = (project / "runs/policy-v1").glob("*-ch06-judge-final.json")
    saved = json.loads(path.read_text("utf-8"))
    cfg = saved["config"]
    assert cfg["judge_model"] == "gemini-3.8-flash"
    assert cfg["judge_prompt"] == "judge-v1"
    assert len(cfg["judge_prompt_hash"]) == 12
    q06 = next(a for a in saved["answers"] if a["id"] == "q06")
    assert q06["grade"]["verdict"] == "틀림" and q06["grade"]["reason"]
    assert q06["grade"]["claims"][0]["supported"] is True
    assert saved["answer_summary"]["correct"]["n"] == 50


HUMAN_8 = ["c024", "c063", "q04", "c103", "c062", "c027", "q07", "c086"]


def test_label_sample_makeup(project):
    sample = load_sample(project / label_sheet.SAMPLE_FILE)
    items = sample["items"]
    groups = {}
    for s in items:
        groups.setdefault(s["group"], []).append(s)
    assert {g: len(v) for g, v in groups.items()} == label_sheet.QUOTA
    assert sum(s["split"] == "보정" for s in items) == 10
    by_id = {s["id"]: s for s in items}
    for qid in ("q04", "q06"):
        assert by_id[qid]["split"] == "확인"
    assert all(s["sheets"] == ["A"] for s in items)  # B 시트 없음


def test_sample_file_is_what_the_draw_gives(project):
    """시트를 다시 쓰지 않고, 같은 뽑기가 같은 표본을 내는지만 본다."""
    setup = prepare()
    final = run_variant(setup, FINAL)
    made = label_sheet.make_sample(setup, final)
    assert made == load_sample(project / label_sheet.SAMPLE_FILE)


def test_sheet_a_has_only_eight_labels(project):
    with (project / SHEET_A).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == COLUMNS and len(rows) == 30
    done = [r["id"] for r in rows if r["정답성"] and r["충실도"]]
    assert done == HUMAN_8  # 결정 14: 저자 A가 매긴 8건
    text = (project / SHEET_A).read_text("utf-8-sig")
    for hidden in ("judge", "보정", "확인용", "4장 맞음"):
        assert hidden not in text
    assert not (project / SHEET_B).exists()
    md = (project / SHEET_A.replace(".csv", ".md")).read_text("utf-8")
    assert "30건 중 8건만 매김" in md and "결정 14" in md


def test_label_sheet_refuses_to_overwrite_labels(project, capsys,
                                                 monkeypatch):
    before = (project / SHEET_A).read_bytes()
    try:
        run(label_sheet, capsys, monkeypatch)
    except SystemExit as e:
        assert "이미 라벨이 든 시트가 있어" in str(e)
    else:
        raise AssertionError("라벨 든 시트를 덮어쓰면 안 됨")
    assert (project / SHEET_A).read_bytes() == before


def test_agreement_gemini_vs_gpt(project, capsys, monkeypatch):
    out = run(agreement, capsys, monkeypatch)
    assert "[기준] 두 번째 채점자 gpt-6.2-sol(OpenAI)" in out
    assert "사람 기준(정답)이 아니라 다른 회사 모델(GPT)과의" in out
    assert ("확인용 20건 정답성: 20건, 일치율 0.70 [0.50, 0.90], "
            "κ 0.35 [0.00, 0.69]") in out
    assert ("표본 30건 정답성: 30건, 일치율 0.73 [0.57, 0.87], "
            "κ 0.41 [0.13, 0.69]") in out
    assert "확인용 20건 충실도: 16건, 일치율 0.94" in out
    assert "두 채점기가 다른 문항 9건:" in out
    assert "API 0회" in out


def test_agreement_human_check_sample(project, capsys, monkeypatch):
    out = run(agreement, capsys, monkeypatch)
    assert f"저자 A가 매긴 8건: {', '.join(HUMAN_8)}" in out
    assert ("사람 대 Gemini 정답성: 8건, 일치율 0.75 [0.50, 1.00]"
            in out)
    assert "사람 대 GPT 정답성: 8건, 일치율 0.50 [0.12, 0.88]" in out
    assert "κ 계산 불가(두 쪽 모두 한 라벨뿐)" in out
    assert ("사람과 Gemini가 다른 문항: q04 정답성(사람 맞음 / Gemini "
            "틀림); q07 정답성(사람 맞음 / Gemini 틀림)") in out


def test_agreement_calibration_before_after(project, capsys,
                                            monkeypatch):
    out = run(agreement, capsys, monkeypatch)
    assert ("사람과 GPT가 다른 보정용 문항(사람을 따름): q07 정답성"
            "(사람 맞음 / GPT 틀림)") in out
    assert "정답성 3개(q07 맞음, c089 틀림, c091 틀림)" in out
    assert "→ judge-v2(해시 069a208012ba)" in out
    assert ("보정 뒤 확인용 20건 정답성: 20건, 일치율 0.80 [0.60, 0.95], "
            "κ 0.58 [0.24, 0.89]") in out
    assert "[④ 판단] 보정 뒤 확인용 20건, GPT 대비 κ ≥ 0.6" in out
    assert "  정답성: 사람 확인 필요\n    근거: κ 0.58 < 0.6\n" in out
    path, = (project / "runs/policy-v1").glob("*-ch06-agreement.json")
    result = json.loads(path.read_text("utf-8"))["result"]
    assert result["reference_is_human"] is False
    assert result["reference"]["judge_model"] == "gpt-6.2-sol"
    assert result["after"]["judge_prompt"] == "judge-v2"
    assert "API 0회" in out


def test_agreement_faith_degenerate_is_on_hold(project, capsys,
                                              monkeypatch):
    """충실도는 GPT가 한 라벨만 매겨 κ가 퇴화 → 판단 보류(결정 day5-17)."""
    out = run(agreement, capsys, monkeypatch)
    assert "κ가 퇴화한 지표는 판단 보류(결정 day5-17)" in out
    assert ("  충실도: 판단 보류(근거 없는 답이 표본에 없음)\n" in out)
    assert ("근거: GPT가 16건 모두 '모두 뒷받침' → 한쪽이 한 라벨뿐이라 "
            "κ는 늘 0(p_e = p_o). 이때 일치율 0.94는 Gemini가 '모두 "
            "뒷받침'을 준 비율과 같아 판단 근거가 못 됨\n") in out
    assert "쓸 만함" not in out and "정의상" not in out
    path, = (project / "runs/policy-v1").glob("*-ch06-agreement.json")
    result = json.loads(path.read_text("utf-8"))["result"]
    assert "agree_min" not in result
    assert result["status"] == {
        "correct": "사람 확인 필요",
        "faith": "판단 보류(근거 없는 답이 표본에 없음)"}
    assert result["gemini_gpt_after"]["faith"]["only"] == [
        "모두 뒷받침", None]


def test_agreement_all_sixty(project, capsys, monkeypatch):
    out = run(agreement, capsys, monkeypatch, "--all")
    assert ("60문항 정답성: 60건, 일치율 0.82 [0.72, 0.92], "
            "κ 0.47 [0.22, 0.71]") in out
    assert "API 0회" in out


def test_agreement_without_gpt_cache_or_key(project, capsys,
                                            monkeypatch):
    (project / "cache/ch06-gpt.jsonl").unlink()
    try:
        run(agreement, capsys, monkeypatch)
    except SystemExit as e:  # gpt 그룹을 깔았는지에 따라 안내가 다르다
        assert ("OPENAI_API_KEY" in str(e)
                or "uv sync --locked --group gpt" in str(e))
    else:
        raise AssertionError("GPT 캐시도 키도 없으면 안내하고 멈춤")


def test_reference_prefers_human_label(project):
    setup = prepare()
    rows = {r.item.id: r for r in run_variant(setup, FINAL)}
    gpt = make_gpt_judge(setup)
    grades = {i: grade_row(gpt, setup, rows[i]) for i in ("q07", "c089")}
    human = {"q07": Label("맞음", "모두 뒷받침", "")}
    ref = agreement.reference(["q07", "c089"], human, grades)
    assert ref["q07"].correct == "맞음"  # GPT는 틀림, 사람을 따름
    assert correct_label(grades["q07"]) == "틀림"
    assert ref["c089"].correct == "틀림" and ref["c089"].reason


def test_calibration_examples_come_from_disagreements(project):
    setup = prepare()
    rows = {r.item.id: r for r in run_variant(setup, FINAL)}
    machine = agreement.Graded({"q04": "틀림", "q01": "맞음"},
                               {"q04": "모두 뒷받침", "q01": NOT_APPLICABLE})
    ref = {"q04": Label("맞음", "일부", "이유 A"),
           "q01": Label("맞음", NOT_APPLICABLE, "")}
    ex_c, ex_f = agreement.examples(["q04", "q01"], rows, ref, machine)
    assert [e.label for e in ex_c] == ["맞음"] and ex_c[0].reason == "이유 A"
    assert [e.label for e in ex_f] == ["일부"] and ex_f[0].id == "q04"
    assert isinstance(ex_c[0], Example)


def test_scoreboard_rows(project, capsys, monkeypatch):
    out = run(scoreboard, capsys, monkeypatch)
    assert "| 검색 | MRR@10 | 50 |" in out and "| 검색 | Hit@1 | 50 |" in out
    assert "| 답변 | 정답성 | 50 | 0.86 [0.76, 0.96] |" in out
    lines = [ln for ln in out.splitlines() if ln.startswith("| 답변")]
    names = [ln.split(" | ")[1] for ln in lines]
    assert names[:2] == ["정답성", "충실도"]  # 결정 day5-8
    assert "| 일치도 대기 |" in lines[0]  # labs.agreement 전
    assert "judge-v1(해시 " in out and "API 0회" in out
    run(agreement, capsys, monkeypatch)
    out = run(scoreboard, capsys, monkeypatch)
    assert "| 답변 | 정답성 | 50 | 0.86 [0.76, 0.96] |" in out
    assert "| 사람 확인 필요 |" in out and "| 일치도 대기 |" not in out
    assert "| 판단 보류(근거 없는 답이 표본에 없음) |" in out


def test_length_bias_table(project, capsys, monkeypatch):
    out = run(length_bias, capsys, monkeypatch)
    assert ("| 기대 답 대비 정답성(맞음 비율) | 0.86 | 0.84 | "
            "-0.02 [-0.06, +0.00] |") in out
    assert ("| 기대 답 없이 1~5점(평균) | 4.68 | 4.54 | "
            "-0.14 [-0.24, -0.06] |") in out
    assert "틀림 → 맞음: 없음 / 맞음 → 틀림: c060" in out
    assert "API 0회" in out


def test_ragas_box_replays_saved_results(project, capsys, monkeypatch):
    out = run(ragas_box, capsys, monkeypatch)
    assert "[Ragas] 저장된 결과에서 30건을 읽음" in out
    assert "| 충실도 | 0.96 [0.88, 1.00] (25건) 인용 청크 대비 |" in out
    assert "FactualCorrectness F1" in out
    assert "c065 우리 아님 / Ragas 모두 뒷받침" in out
    assert "저자 A가 매긴 8건만(작은 표본)" in out and "API 0회" in out
