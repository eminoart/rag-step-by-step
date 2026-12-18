"""7장 단계 파일(_steps/)이 그 시점의 완성 코드로 도는지 확인한다.
03은 parse.py(pypdf만, 표 처리 전), 07은 chunk.py(고정 길이·문장만).
단계 파일이 하는 일은 완성본의 같은 설정과 글자까지 같아야 한다.
"""

import importlib.util
from pathlib import Path

import pytest

from ragkit.chunk import ChunkConfig, split
from ragkit.parse import ReadConfig, read_folder

ROOT = Path(__file__).parents[1]
STEPS = ROOT / "_steps"
FIN = ROOT / "data/fintech"


def load_step(name: str, file: str):
    path = STEPS / name / "src/ragkit" / file
    if not path.exists():  # 독자 저장소에는 _steps/가 없다
        pytest.skip(f"단계 파일이 없음: _steps/{name}")
    stem = file.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(f"{stem}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("mode", ["basic", "layout"])
def test_step03_pypdf_matches_final(mode):
    step = load_step("03-pdf-text", "parse.py")
    old = step.read_folder(FIN, step.ReadConfig(mode))
    new = read_folder(FIN, ReadConfig(mode, False, "rows", True))
    assert [d.id for d in old] == [d.id for d in new]
    assert all(a.text == b.text and a.meta == b.meta
               for a, b in zip(old, new))


def test_step03_has_no_table_reader():
    step = load_step("03-pdf-text", "parse.py")
    assert step.PDF_MODES == (None, "basic", "layout")
    with pytest.raises(ValueError):
        step.read_folder(FIN, step.ReadConfig("plumber"))


@pytest.mark.parametrize("method", ["fixed", "sentence"])
def test_step07_chunks_match_final(method):
    step = load_step("07-chunk-sentence", "chunk.py")
    docs = read_folder(FIN)
    old = step.split(docs, step.ChunkConfig(method, 500, 100))
    new = split(docs, ChunkConfig(method, 500, 100))
    assert [(c.doc_id, c.start, c.end, c.text, c.meta) for c in old] == \
        [(c.doc_id, c.start, c.end, c.text, c.meta) for c in new]
    assert step.METHODS == ("fixed", "sentence")
