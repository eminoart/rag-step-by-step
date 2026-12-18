"""4장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요)."""

import csv
import shutil
from pathlib import Path

import pytest

from ragkit.eval import report
from ragkit.eval.evalset import load_evalset
from ragkit.eval.review_sheet import COLUMNS, read_review
from ragkit.labs import (
    answer_check, bootstrap_demo, chunk_ids, evaluate, freeze_evalset,
    make_evalset, metric_calc, review_sample, variants,
)

ROOT = Path(__file__).parents[1]
DRAFT = "policy-v1-draft"
PIN = ("--evalset", DRAFT)  # 동결본이 생겨도 이 숫자는 초안 기준


# 작업 폴더에서 실습하다 생긴 파일(-new 시트, 과제 산출물 own/)은
# 사본에 옮기지 않는다. 테스트가 실습 순서에 따라 달라지지 않게
SKIP = shutil.ignore_patterns("*-review-new.*", "own")
# 12~16장 문서·캐시(약 60MB)는 그 장 테스트만 옮긴다(사본마다 디스크를 씀)
SKIP_PART3 = shutil.ignore_patterns("*-review-new.*", "own", "k8s-ko",
                                    "ch12-*", "ch13-*", "techdocs-v1*",
                                    "law-kr", "ch14-*", "law-v1*",
                                    "ch15-*", "ch16-*")


def copy_project(src: Path, dst: Path, ignore=SKIP_PART3) -> None:
    for name in ("data", "cache", "evalsets"):
        shutil.copytree(src / name, dst / name, ignore=ignore)


@pytest.fixture
def project(monkeypatch, tmp_path):
    """프로젝트 사본(임시 폴더)에서 키 없이 실행한다. 저장소는 그대로."""
    copy_project(ROOT, tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)  # 6장
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def run(module, capsys, monkeypatch, *args) -> str:
    monkeypatch.setattr("sys.argv", [module.__name__, *args])
    module.main()
    return capsys.readouterr().out


def test_make_evalset_replays_same_draft(project, capsys, monkeypatch):
    before = load_evalset(DRAFT)[1]["file_hash"]
    out = run(make_evalset, capsys, monkeypatch)
    assert "[② 합성] gemini-3.8-flash 120회" in out
    assert "2장 10 + 새 50 = 60문항" in out
    assert "API 0회" in out
    assert load_evalset(DRAFT)[1]["file_hash"] == before
    assert (project / "evalsets/review/policy-v1-review.md").exists()


SHEET = "evalsets/review/policy-v1-review.csv"
NEW_SHEET = "evalsets/review/policy-v1-review-new.csv"


def test_make_evalset_keeps_judged_sheet(project, capsys, monkeypatch):
    """작가 판정이 든 시트는 그대로, 빈 시트는 -new로."""
    before = (project / SHEET).read_bytes()
    out = run(make_evalset, capsys, monkeypatch)
    assert "이미 검토한 시트가 있어(판정 60개)" in out
    assert (project / SHEET).read_bytes() == before
    new = read_review(project / NEW_SHEET)
    assert len(new) == 75 and not any(r["판정"] for r in new)
    assert (project / NEW_SHEET).with_suffix(".md").exists()
    assert f"{NEW_SHEET}(.md)" in out


def test_make_evalset_overwrite_review(project, capsys, monkeypatch):
    out = run(make_evalset, capsys, monkeypatch, "--overwrite-review")
    assert "[검토 시트]" not in out
    assert not any(r["판정"] for r in read_review(project / SHEET))
    assert not (project / NEW_SHEET).exists()


def test_make_evalset_stops_when_both_judged(project, capsys, monkeypatch):
    shutil.copy(project / SHEET, project / NEW_SHEET)
    with pytest.raises(SystemExit, match="모두 판정이 있습니다"):
        run(make_evalset, capsys, monkeypatch)


def test_evaluate_show_before_after(project, capsys, monkeypatch):
    """c059: 같은 상위 5개, 초안 정답지는 1위, 동결본은 3위."""
    out = run(evaluate, capsys, monkeypatch, "--show", "c059",
              "--vs", DRAFT)
    assert "| 1 | faq-04 0–500 | 0.780 | ① | - |" in out
    assert "| 3 | ntc-02 0–349 | 0.739 | - | ① |" in out
    assert "| MRR@10 | 1.00 | 0.33 |" in out
    assert "| Hit@1 | 1.00 | 0.00 |" in out
    assert "API 0회" in out
    assert not (project / "runs").exists()  # 기록을 남기지 않는다


def test_evaluate_v0(project, capsys, monkeypatch):
    out = run(evaluate, capsys, monkeypatch, *PIN)
    assert "[주의] policy-v1-draft은 사람 검토 전 초안" in out
    assert "| Recall@5 | 0.96 [0.90, 1.00] |" in out
    lines = out.splitlines()
    first = lines.index("| 지표 | 점수 [95% 구간] |")
    assert lines[first + 2].startswith("| MRR@10 | 0.92 [")
    assert lines[first + 3].startswith("| Hit@1 |")
    assert "| 유형 | 문항 | MRR@10 [95% 구간] | Hit@1 [95% 구간] |" in out
    assert "API 0회" in out
    saved = list((project / "runs" / DRAFT).glob("*-v0.json"))
    assert len(saved) == 1


def test_metric_calc_hand_equals_code(project, capsys, monkeypatch):
    out = run(metric_calc, capsys, monkeypatch, *PIN)
    assert out.count("(손 계산과 같음)") == 2
    assert "[MRR@10] 첫 정답 청크 순위 4 → 1/4 = 0.25" in out


def test_bootstrap_demo(project, capsys, monkeypatch):
    out = run(bootstrap_demo, capsys, monkeypatch, *PIN)
    assert "[① 작은 예] 문항 5개 점수 [1, 0, 1, 1, 0], 평균 0.60" in out
    assert "[② v0 Hit@1]" in out
    assert "[③ 전체 50문항] 0.88 [0.78, 0.96]" in out
    assert "API 0회" in out


def test_variants_and_report(project, capsys, monkeypatch):
    out = run(variants, capsys, monkeypatch, *PIN)
    assert "| 기준(v0) | 1.00(9문항) | 0.92" in out and "API 0회" in out
    assert "| MRR@10 [95% 구간] | 차이 [95% 구간] | Hit@1 [95% 구간]" in out
    folder = project / "runs" / DRAFT
    new = next(folder.glob("*-q-doc-prefix.json"))
    base = next(folder.glob("*-v0.json"))
    out = run(report, capsys, monkeypatch, str(new), "--base", str(base))
    assert "[비교] v0" in out and "| MRR@10 |" in out


def test_chunk_ids_fail_after_rechunk(project, capsys, monkeypatch):
    out = run(chunk_ids, capsys, monkeypatch, *PIN)
    big = next(x for x in out.splitlines() if x.startswith("| 500자"))
    small = next(x for x in out.splitlines() if x.startswith("| 300자"))
    assert big.count("0.96 [0.90, 1.00]") == 3  # 만들 때와 같으면 세 판 같음
    assert "| 0.13 [" in small  # 해시 id판은 거의 다 틀림
    assert "API 0회" in out


def test_answer_check(project, capsys, monkeypatch):
    out = run(answer_check, capsys, monkeypatch, *PIN)
    assert "답이 틀린 문항 2개" in out
    assert "q04 절차    틀림*" in out and "API 0회" in out
    assert "(사람 판정: 3영업일은 댔지만" in out
    assert "작가 확인" not in out and "day3" not in out  # 편집 기록은 빼고
    assert "[표시] *: 2장에서 사람이 고친 판정" in out


def test_copy_skips_practice_leftovers(tmp_path):
    """실습 뒤 작업 폴더(-new 시트·own/)를 복사해도 사본은 깨끗하다."""
    work = tmp_path / "work"
    for path in ("data/a.md", "cache/ch04-x.jsonl", "cache/own/t.jsonl",
                 "evalsets/review/policy-v1-review.csv",
                 "evalsets/review/policy-v1-review-new.csv",
                 "evalsets/review/policy-v1-review-new.md",
                 "evalsets/own/t-draft.jsonl"):
        (work / path).parent.mkdir(parents=True, exist_ok=True)
        (work / path).write_text("x", "utf-8")
    copy_project(work, tmp_path / "copy")
    made = {str(p.relative_to(tmp_path / "copy"))
            for p in (tmp_path / "copy").rglob("*") if p.is_file()}
    assert made == {"data/a.md", "cache/ch04-x.jsonl",
                    "evalsets/review/policy-v1-review.csv"}


def test_evaluate_stops_when_doc_changed(project, capsys, monkeypatch):
    """문서 한 글자를 바꾸면 근거가 어긋난 문항 id를 찍고 멈춘다."""
    leave = project / "data/policy/leave.md"
    text = leave.read_text("utf-8")
    leave.write_text(text.replace("3영업일 전까지 인사", "5영업일 전까지 인사"),
                     "utf-8")
    with pytest.raises(SystemExit, match="평가 세트 policy-v1을 만들 때와"):
        run(evaluate, capsys, monkeypatch)
    with pytest.raises(SystemExit, match=r"q01"):
        run(evaluate, capsys, monkeypatch)


def test_review_sample(project, capsys, monkeypatch):
    out = run(review_sample, capsys, monkeypatch)
    assert out.count("판정: 유지 / 고침 / 버림") == 10
    assert "[검토 기준]" in out


def write_sheet(sheet: Path, rows: list[dict]) -> None:
    with sheet.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def unfreeze(project: Path) -> None:
    """저장소의 동결본을 지워 검토 전으로 되돌린다(사본에서만)."""
    for suffix in (".jsonl", ".meta.json"):
        (project / f"evalsets/policy-v1{suffix}").unlink()


def test_frozen_evalset(project, capsys, monkeypatch):
    """작가 검토(유지 59, c059 고침)로 동결한 policy-v1."""
    items, meta = load_evalset("policy-v1")
    assert meta["status"] == "frozen" and meta["reviewer"] == "작가"
    assert meta["review"] == {"본 고침": 1, "본 유지": 59, "예비 안 씀": 15}
    c059 = next(i for i in items if i.id == "c059")
    assert [e.doc_id for e in c059.evidence] == ["ntc-02", "reg-02"]
    assert "주 3일" in c059.answer
    # 사실표 키도 고친 답·근거로(초안은 옛 FAQ 값 faq4.days_old)
    assert c059.facts == ["ntc2.days", "hours.flex_start"]
    assert c059.outdated == []
    out = run(evaluate, capsys, monkeypatch)  # 동결본이 기본
    assert "[평가 세트] policy-v1:" in out and "[주의]" not in out
    assert "| MRR@10 | 0.90 [0.83, 0.96] |" in out
    assert "| Hit@1 | 0.86 [0.76, 0.94] |" in out
    assert "API 0회" in out


def test_freeze_after_review(project, capsys, monkeypatch):
    unfreeze(project)
    sheet = project / "evalsets/review/policy-v1-review.csv"
    rows = read_review(sheet)
    for row in rows:  # 모두 '유지', 하나만 버림 → 예비로 채운다
        row["판정"] = "버림" if row["id"] == "c001" else "유지"
    write_sheet(sheet, rows)
    out = run(freeze_evalset, capsys, monkeypatch, "--reviewer", "테스트")
    assert "[동결] 60문항" in out and "본 버림 1" in out
    items, meta = load_evalset("policy-v1")
    assert "c001" not in {i.id for i in items}
    assert meta["status"] == "frozen" and meta["reviewer"] == "테스트"
    with pytest.raises(SystemExit, match="이미 동결했습니다"):
        run(freeze_evalset, capsys, monkeypatch, "--reviewer", "테스트")


def test_alternative_evidence_after_freeze(project, capsys, monkeypatch):
    """q08에 faq-03 문장을 대안 근거로: 1위 faq-03 청크도 정답."""
    unfreeze(project)
    sheet = project / "evalsets/review/policy-v1-review.csv"
    rows = read_review(sheet)
    for row in rows:
        row["판정"] = "유지"
        if row["id"] == "q08":
            row["판정"] = "고침"
            row["고친 근거"] = ('+alt faq-03 "업무용 노트북에 문제가 생기면 '
                             '사내 메신저의 #it-help 채널에"')
    write_sheet(sheet, rows)
    run(freeze_evalset, capsys, monkeypatch, "--reviewer", "테스트")
    run(evaluate, capsys, monkeypatch, "--evalset", "policy-v1")
    saved = report.load_run(next((project / "runs/policy-v1").glob("*.json")))
    q08 = next(r for r in saved["rows"] if r["id"] == "q08")
    assert q08["scores"]["mrr@10"] == 1.0  # 초안에서는 0.25(4위)
    assert q08["scores"]["recall@1"] == 1.0
    assert q08["scores"]["hit@1"] == 1.0
    others = [r for r in saved["rows"] if r["id"] != "q08"]
    draft = run(evaluate, capsys, monkeypatch, *PIN)
    base = report.load_run(next((project / "runs" / DRAFT).glob("*.json")))
    old = {r["id"]: r["scores"] for r in base["rows"]}
    assert all(r["scores"] == old[r["id"]] for r in others)  # 나머지 그대로
    assert old["q08"]["mrr@10"] == 0.25 and "Recall@5 | 0.96" in draft
