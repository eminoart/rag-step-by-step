"""16장 끝: 내 문서 초안 → 동결 → 기준선 대 바꾼 칸 → 보고서(키 없이)."""

import json
import shutil

import pytest

from own_fakes import DOCS, BigramEmbed, QuoteSynth, fill_review
from ragkit.eval.evalset import load_evalset
from ragkit.labs import freeze_own, make_evalset, own_report
from ragkit.labs.own_cells import BASELINE, CHANGES, adopt, make_chunks
from ragkit.eval.bootstrap import Interval


@pytest.fixture
def project(monkeypatch, tmp_path):
    """빈 프로젝트 폴더 + my-docs(예시 문서 5개). 키 없음, 가짜 모델."""
    shutil.copytree(DOCS, tmp_path / "my-docs")
    monkeypatch.chdir(tmp_path)
    for key in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    synth, embed = QuoteSynth(), BigramEmbed()
    monkeypatch.setattr(make_evalset, "synth_gemini", lambda: synth)
    monkeypatch.setattr("ragkit.labs.common.GeminiLLM", lambda: embed)
    return tmp_path, embed


def run(capsys, monkeypatch, module, *args) -> str:
    monkeypatch.setattr("sys.argv", [module.__name__, *args])
    module.main()
    return capsys.readouterr().out


def draft(capsys, monkeypatch) -> None:
    run(capsys, monkeypatch, make_evalset, "--docs", "my-docs",
        "--n", "20", "--yes")


def frozen(capsys, monkeypatch, tmp_path) -> str:
    draft(capsys, monkeypatch)
    fill_review(tmp_path / "evalsets/own/review/my-docs-review.csv")
    return run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
               "--reviewer", "나")


def files(folder) -> set[str]:
    return {str(p.relative_to(folder)) for p in folder.rglob("*")
            if p.is_file()}


def test_freeze_applies_review(project, capsys, monkeypatch):
    tmp_path, _ = project
    out = frozen(capsys, monkeypatch, tmp_path)
    assert "본 버림 1" in out and "[저장] evalsets/own/my-docs.jsonl" in out
    draft_items, _ = load_evalset("my-docs-draft", make_evalset.OWN_DIR)
    items, meta = load_evalset("my-docs", make_evalset.OWN_DIR)
    assert len(items) == len(draft_items) - 1
    assert meta["status"] == "frozen" and meta["reviewer"] == "나"
    assert meta["from"] == "my-docs-draft" and meta["docs"] == "my-docs"


def test_freeze_guards(project, capsys, monkeypatch):
    tmp_path, _ = project
    with pytest.raises(SystemExit, match="초안을 찾지 못했습니다"):
        run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
            "--reviewer", "나", "--sheet", "my-docs/leave.md")
    draft(capsys, monkeypatch)
    with pytest.raises(SystemExit, match="판정이 빠졌습니다"):
        run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
            "--reviewer", "나")  # 빈 시트
    fill_review(tmp_path / "evalsets/own/review/my-docs-review.csv")
    run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
        "--reviewer", "나")
    before = (tmp_path / "evalsets/own/my-docs.jsonl").read_text("utf-8")
    with pytest.raises(SystemExit, match="이미 동결했습니다"):
        run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
            "--reviewer", "남")
    after = (tmp_path / "evalsets/own/my-docs.jsonl").read_text("utf-8")
    assert before == after  # 덮어쓰지 않는다
    out = run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
              "--reviewer", "남", "--version", "my-docs.1")
    assert "evalsets/own/my-docs.1.jsonl" in out


def test_docs_changed_after_draft(project, capsys, monkeypatch):
    tmp_path, _ = project
    draft(capsys, monkeypatch)
    fill_review(tmp_path / "evalsets/own/review/my-docs-review.csv")
    with (tmp_path / "my-docs/leave.md").open("a", encoding="utf-8") as f:
        f.write("\n덧붙인 줄.\n")
    with pytest.raises(SystemExit, match="문서 해시 불일치"):
        run(capsys, monkeypatch, freeze_own, "--name", "my-docs",
            "--reviewer", "나")


def test_report_needs_frozen_set(project, capsys, monkeypatch):
    draft(capsys, monkeypatch)
    with pytest.raises(SystemExit, match="labs.freeze_own"):
        run(capsys, monkeypatch, own_report, "--name", "my-docs",
            "--change", "hybrid", "--dry-run")


def test_dry_run_calls_nothing(project, capsys, monkeypatch):
    tmp_path, embed = project
    frozen(capsys, monkeypatch, tmp_path)
    calls, before = embed.embed_calls, files(tmp_path)
    out = run(capsys, monkeypatch, own_report, "--name", "my-docs",
              "--change", "chunk-800", "--dry-run")
    rule = out.index("[규칙] 결과를 보기 전에 정한 규칙")
    assert rule < out.index("[예상] 임베딩")
    assert "[주의] 문서 글과 질문이 Gemini API로 나갑니다" in out
    assert "API 0회" in out
    assert embed.embed_calls == calls and files(tmp_path) == before


def test_stops_without_yes(project, capsys, monkeypatch):
    tmp_path, embed = project
    frozen(capsys, monkeypatch, tmp_path)
    calls = embed.embed_calls
    with pytest.raises(SystemExit, match="--yes"):
        run(capsys, monkeypatch, own_report, "--name", "my-docs",
            "--change", "hybrid")  # pytest의 stdin은 터미널이 아니다
    assert embed.embed_calls == calls


def test_report_end_to_end(project, capsys, monkeypatch):
    tmp_path, embed = project
    frozen(capsys, monkeypatch, tmp_path)
    out = run(capsys, monkeypatch, own_report, "--name", "my-docs",
              "--change", "hybrid", "--yes")
    assert out.index("[규칙]") < out.index("| Hit@1 |")
    assert "[판정] 하이브리드 RRF(8장): " in out
    report = (tmp_path / "reports/own-my-docs.md").read_text("utf-8")
    assert report.startswith("# my-docs 검색 개선 보고서")
    assert "**결정** " in report and "| MRR@10 |" in report
    assert "(누가 어떤 질문을 하는데" in report  # 사람이 채울 칸
    runs = sorted((tmp_path / "runs/my-docs").glob("*.json"))
    assert [p.name.split("-own-")[1] for p in runs] == [
        "baseline.json", "hybrid.json"]
    row = json.loads(runs[1].read_text("utf-8"))
    assert row["evalset"]["status"] == "frozen"
    made = files(tmp_path) - {f"my-docs/{p.name}" for p in DOCS.iterdir()}
    assert all(f.startswith(("evalsets/own/", "cache/own/", "logs/",
                             "runs/my-docs/", "reports/own-"))
               for f in made), made

    # 다시: 보고서가 있으면 멈추고, --overwrite면 캐시에서 API 0회
    with pytest.raises(SystemExit, match="--overwrite"):
        run(capsys, monkeypatch, own_report, "--name", "my-docs",
            "--change", "hybrid", "--yes")
    calls = embed.embed_calls
    out = run(capsys, monkeypatch, own_report, "--name", "my-docs",
              "--change", "hybrid", "--overwrite")
    assert "캐시 " in out and "API 0회" in out
    assert embed.embed_calls == calls


def test_chunk_changes_differ(project):
    from ragkit.eval.own_docs import read_folder
    from ragkit.labs.own_cells import as_docs
    tmp_path, _ = project
    docs = as_docs(read_folder(tmp_path / "my-docs"))
    sizes = {n: len(make_chunks(c, docs)) for n, c in CHANGES.items()}
    base = len(make_chunks(BASELINE, docs))
    assert sizes["chunk-800"] < base < sizes["chunk-300"]
    assert sizes["hybrid"] == base  # 청크는 그대로, 검색만 바꾼다


def test_adopt_rule():
    up, flat = Interval(0.1, 0.02, 0.2), Interval(0.1, 0.0, 0.2)
    assert adopt({"hit@1": up, "mrr@10": up})
    assert not adopt({"hit@1": up, "mrr@10": flat})  # 0이면 못 넘음
