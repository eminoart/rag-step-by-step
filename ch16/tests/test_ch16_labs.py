"""16장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요).

직접 칸은 ch07 캐시, LangChain 칸은 ch16-embed·ch16-answers·
ch16-judge, 지연은 ch16-latency, 보고서는 reports/numbers.toml.
"""

import shutil
import tomllib
from pathlib import Path

import pytest

pytest.importorskip("langchain_core", reason="uv sync --group framework 필요")

from ragkit.labs import (  # noqa: E402
    ch16_latency, ch16_lines, ch16_port, ch16_report,
)

from test_ch04_labs import ROOT, SKIP, copy_project, run  # noqa: E402

BOOK = ROOT.parents[1]  # books/rag-chatbot(책 저장소에서만 있음)


@pytest.fixture
def project(monkeypatch, tmp_path):
    copy_project(ROOT, tmp_path, ignore=SKIP)
    shutil.copytree(ROOT / "reports", tmp_path / "reports")
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path


def test_port_replays_without_key(project, capsys, monkeypatch):
    out = run(ch16_port, capsys, monkeypatch)
    assert "| 지표 | 직접(2부 최종) | LangChain 기본값 | LangChain 맞춤 |" \
        in out
    assert "→ 판정: " in out
    assert "| Hit@1 | 0.67 [0.55, 0.78] |" in out  # 직접 = 7장 ⑤
    assert "API 0회" in out


def test_lines_counts(capsys, monkeypatch):
    out = run(ch16_lines, capsys, monkeypatch)
    direct = ch16_lines.count(ch16_lines.DIRECT)
    port = ch16_lines.count(ch16_lines.PORT)
    assert f"| 직접(2부 최종) | {direct} | - | {direct} |" in out
    assert port < direct


@pytest.mark.skipif(not (ROOT / "cache/ch16-latency.jsonl").exists(),
                    reason="지연 기록 없음(NOT_RUN.md)")
def test_latency_replays(project, capsys, monkeypatch):
    out = run(ch16_latency, capsys, monkeypatch)
    assert "| 직접(2부 최종) | 76 |" in out
    assert "| LangChain 맞춤 | 76 |" in out


def test_report_is_reproducible(project, capsys, monkeypatch):
    out = run(ch16_report, capsys, monkeypatch)
    assert "[보고서] reports/final.md 다시 씀" in out
    made = (project / "reports/final.md").read_text("utf-8")
    assert made == (ROOT / "reports/final.md").read_text("utf-8")
    assert "부끼리 점수를 견주지 않는다" in made


def each(source, quote):
    """quote는 글 하나 또는 같은 파일의 여러 글."""
    many = quote if isinstance(quote, list) else [quote]
    for q in many:
        yield source, q


def quotes():
    numbers = tomllib.loads((ROOT / "reports/numbers.toml")
                            .read_text("utf-8"))
    for p in numbers["part"]:
        for m in p["metric"]:
            yield p["source"], m["quote"]
        for key in ("cost", "changed", "cost_note", "after_cache"):
            if f"{key}_quote" in p:
                yield from each(p[f"{key}_source"], p[f"{key}_quote"])
    for row in numbers["rejected"] + numbers["limit"]:
        yield from each(row["source"], row["quote"])


def book_file(source: str) -> Path:
    if source.startswith("reviews/"):
        return BOOK / source
    return BOOK / "code" / source


@pytest.mark.parametrize("source,quote", list(quotes()))
def test_numbers_come_from_chapter_outputs(source, quote):
    path = book_file(source)
    if not path.exists():
        pytest.skip(f"{source} 없음(책 저장소 밖의 사본)")
    assert quote in path.read_text("utf-8")
