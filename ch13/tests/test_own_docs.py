"""장 끝 과제: 내 문서 폴더로 평가 세트 초안(가짜 LLM, 키 없이)."""

import json
import re

import pytest

from ragkit.eval.evalset import load_evalset
from ragkit.eval.own_docs import (
    DocsError, own_plan, read_folder, sample_own_tasks,
)
from ragkit.eval.review_sheet import read_review
from ragkit.labs import make_evalset
from ragkit.llm import Embeddings, Generation, Usage, add_task_prefix

GUIDE = """---
title: 팀 온보딩 안내
---
# 온보딩

첫 주에는 노트북을 받고 계정을 만듭니다.
노트북 수령은 입사 첫날 오전 10시까지 3층 안내 데스크에서 합니다.
사내 메신저 계정은 팀장이 승인하면 하루 안에 열립니다.
"""
FAQ = """배포 자주 묻는 질문

배포는 매주 화요일과 목요일 오후 2시에 합니다.
긴급 배포는 당직자 두 명이 승인해야 합니다.
배포가 실패하면 30분 안에 이전 판으로 되돌립니다.
"""


class SynthFake:
    """합성 프롬프트의 [문서] 첫 줄을 인용해 JSON으로 답하는 가짜."""

    model = "gemini-3.8-flash"
    embed_model = "gemini-embedding-2"
    embed_dim = 64

    def __init__(self):
        self.gen_config = {"response_mime_type": "application/json"}
        self.generate_calls = 0

    def generate(self, prompt, *, system=None):
        self.generate_calls += 1
        n = self.generate_calls
        row = {"question": f"테스트 질문 {n}번은 어떻게 되나요?",
               "answer": "문서에 없음.", "quotes": []}
        if "[유형] 답 없음" not in prompt:
            doc_id, line = re.search(
                r"\[문서 doc_id=(\S+)\] .*\n(.+)", prompt).groups()
            # 첫 후보만 인용에 없는 숫자를 넣어 ④에 걸리게 한다
            row["answer"] = line + (" 단, 99일 안에." if n == 1 else "")
            row["quotes"] = [{"doc_id": doc_id, "quote": line}]
        text = json.dumps(row, ensure_ascii=False)
        return Generation(text, self.model, Usage(100, 50), "STOP", "fake")

    def embed_text(self, text, task):
        return add_task_prefix(text, task)

    def embed(self, texts, *, task="document"):
        # 질문 번호 자리만 1: 서로 다른 질문은 코사인 0(중복 아님)
        vectors = []
        for t in texts:
            v = [0.0] * self.embed_dim
            v[int(re.search(r"\d+", t).group())] = 1.0
            vectors.append(v)
        return Embeddings(vectors, self.embed_model, Usage(5 * len(texts)))


@pytest.fixture
def own(monkeypatch, tmp_path):
    """빈 프로젝트 폴더 + 문서 2개. 키 없음, 가짜 합성 모델."""
    docs = tmp_path / "team-docs"
    docs.mkdir()
    (docs / "onboarding.md").write_text(GUIDE, "utf-8")
    (docs / "deploy.txt").write_text(FAQ, "utf-8")
    (docs / "logo.png").write_bytes(b"\x89PNG")  # 건너뛰는 파일
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    fake = SynthFake()
    monkeypatch.setattr(make_evalset, "synth_gemini", lambda: fake)
    return fake


def run(capsys, monkeypatch, *args) -> str:
    monkeypatch.setattr("sys.argv", ["make_evalset", *args])
    make_evalset.main()
    return capsys.readouterr().out


def files(folder, base=None) -> set[str]:
    base = base or folder
    return {str(p.relative_to(base)) for p in folder.rglob("*")
            if p.is_file()}


def test_read_folder_titles_and_ids(own, tmp_path):
    docs = {d.id: d for d in read_folder(tmp_path / "team-docs")}
    assert sorted(docs) == ["deploy", "onboarding"]
    assert docs["onboarding"].title == "팀 온보딩 안내"  # 머리말 title
    assert not docs["onboarding"].text.startswith("---")
    assert docs["deploy"].title == "deploy"  # '# ' 줄이 없으면 파일 이름


def test_read_folder_errors(tmp_path):
    (tmp_path / "a.md").write_text("# 가\n\n본문", "utf-8")
    (tmp_path / "a.txt").write_text("본문", "utf-8")
    with pytest.raises(DocsError, match="id가 겹칩니다"):
        read_folder(tmp_path)
    (tmp_path / "a.txt").write_bytes("본문".encode("cp949"))
    (tmp_path / "a.txt").rename(tmp_path / "b.txt")
    with pytest.raises(DocsError, match="UTF-8"):
        read_folder(tmp_path)


def test_plan_and_tasks(own, tmp_path):
    assert own_plan(20) == {"사실": 10, "절차": 6, "답 없음": 4}
    assert sum(own_plan(3).values()) == 3
    docs = {d.id: d for d in read_folder(tmp_path / "team-docs")}
    tasks = sample_own_tasks(docs, 6)
    assert [t.type for t in tasks].count("답 없음") == 1
    assert tasks == sample_own_tasks(docs, 6)  # 시드 0: 늘 같은 일


def test_dry_run_calls_nothing(own, tmp_path, capsys, monkeypatch):
    before = files(tmp_path)
    out = run(capsys, monkeypatch, "--docs", "team-docs", "--n", "6",
              "--dry-run")
    assert "[문서] team-docs: .md·.txt 2개" in out
    assert "(다른 파일 1개는 건너뜀)" in out
    assert "[예상] 합성 gemini-3.8-flash 6회(캐시 0회)" in out
    assert "API 0회" in out
    assert own.generate_calls == 0
    assert files(tmp_path) == before  # 아무 파일도 만들지 않는다


def test_stops_without_yes(own, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_evalset", "--docs", "team-docs"])
    with pytest.raises(SystemExit, match="--yes"):
        make_evalset.main()  # pytest의 stdin은 터미널이 아니다
    assert own.generate_calls == 0


def test_own_docs_end_to_end(own, tmp_path, capsys, monkeypatch):
    out = run(capsys, monkeypatch, "--docs", "team-docs", "--n", "6",
              "--name", "team", "--yes")
    assert "[② 합성] gemini-3.8-flash 6회" in out
    assert "④ 숫자 불일치" in out and "99일" in out  # 사실표 없이 인용만
    assert "[초안] 통과한 5문항 모두" in out
    items, meta = load_evalset("team-draft", make_evalset.OWN_DIR)
    assert len(items) == 5 and meta["facts"] is None
    assert all(not i.facts and not i.outdated for i in items)
    assert {i.tags["type"] for i in items} == {"사실", "절차", "답 없음"}
    rows = read_review(tmp_path / "evalsets/own/review/team-review.csv")
    assert [r["묶음"] for r in rows] == ["본"] * 5  # 예비 없음
    # 산출물은 own/ 두 폴더에만(.gitignore 대상). 책 파일은 건드리지 않음
    made = files(tmp_path) - files(tmp_path / "team-docs", tmp_path)
    assert "cache/own/team-synth.jsonl" in made
    assert all(f.startswith(("evalsets/own/", "cache/own/", "logs/"))
               for f in made), made

    # 다시 돌리면 캐시에서 재생: 묻지 않고 API 0회
    out = run(capsys, monkeypatch, "--docs", "team-docs", "--n", "6",
              "--name", "team")
    assert "합성 gemini-3.8-flash 0회(캐시 6회)" in out
    assert "API 0회" in out and own.generate_calls == 6


def test_name_guard(own, capsys, monkeypatch):
    monkeypatch.setattr("sys.argv", ["make_evalset", "--docs", "team-docs",
                                     "--name", "../policy", "--dry-run"])
    with pytest.raises(SystemExit, match="글자·숫자·-·_만"):
        make_evalset.main()
