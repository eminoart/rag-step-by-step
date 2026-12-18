"""평가 세트(4장): 항목 형식, 근거 구간 찾기, 저장과 동결.

한 항목 = 질문 · 기대 답 · 근거 구간 · 답할 수 있는가 · 태그.
근거는 청크 번호가 아니라 문서 안 글자 위치(start·end)로 적는다.
청크 크기를 바꿔도(7장) 평가 세트를 다시 만들지 않으려고.

만드는 절차: ① 구간 뽑기 → ② LLM 합성(synth.py) → ③ 인용 위치 계산
→ ④ 규칙 필터(filters.py) → ⑤ 사람 검토(review_sheet.py) → ⑥ 동결.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ragkit.facts import FactTable
from ragkit.pipeline import Doc

EVALSET_DIR = Path("evalsets")


@dataclass(frozen=True)
class Evidence:
    doc_id: str
    start: int  # 문서 text 안 위치: text[start:end] == quote
    end: int
    quote: str
    # 대안 근거: group이 같은 구간은 어느 하나만 찾아도 그 근거를 찾은 것
    group: str | None = None
    # 값 근거(7장): 위치 대신 값. 같은 문서 청크가 이 값을 담으면 찾은 것
    value: str | None = None
    where: str | None = None  # 조항 또는 표·행(사람이 읽는 위치)


@dataclass(frozen=True)
class EvalItem:
    id: str
    question: str
    answer: str  # 기대 답(사람이 읽는 문장)
    evidence: list[Evidence]
    answerable: bool
    tags: dict  # type · style(demo/real) · source(seed/synth) · difficulty
    facts: list[str] = field(default_factory=list)  # 사실표 키(선택)
    outdated: list[str] = field(default_factory=list)  # 옛 규정 값 키
    expect: str | None = None  # 예/아니요 질문의 기대 결론(2장)


class FrozenChangedError(RuntimeError):
    """동결한 평가 세트 파일이 머리 정보의 해시와 다를 때."""


class DocsChangedError(RuntimeError):
    """문서가 평가 세트를 만들 때와 달라 근거 위치를 믿을 수 없을 때."""


# ---- 근거 구간 찾기

# 낱말 사이: 공백·줄바꿈, 또는 줄바꿈 뒤 목록 기호("\n- ", "\n2. ")
_GAP = r"\s+(?:(?:[-*]|\d+\.)\s+)?"


def locate(text: str, quote: str) -> tuple[int, int] | None:
    """quote가 text 어디에 있나. 띄어쓰기·줄바꿈·목록 기호는 봐준다."""
    words = quote.split()
    if not words:
        return None
    pattern = _GAP.join(re.escape(w) for w in words)
    found = re.search(pattern, text)
    return (found.start(), found.end()) if found else None


def make_evidence(doc: Doc, quote: str) -> Evidence | None:
    """인용문으로 근거 구간을 만든다. 원문에 없으면 None."""
    quote = quote.strip().strip("'\"‘’“”")
    where = locate(doc.text, quote)
    if where is None:
        return None
    start, end = where
    return Evidence(doc.id, start, end, doc.text[start:end])


# 문장 경계: 마침표 뒤 공백, 또는 들여쓰지 않은 줄바꿈
_BOUNDARY = re.compile(r"(?<=[.?!])\s+|\n(?![ \t])")


def sentence_around(doc: Doc, start: int) -> Evidence:
    """start가 든 문장 하나를 근거 구간으로."""
    left, right = 0, len(doc.text)
    for mark in _BOUNDARY.finditer(doc.text):
        if mark.end() <= start:
            left = mark.end()
        elif mark.start() >= start:
            right = mark.start()
            break
    return Evidence(doc.id, left, right, doc.text[left:right])


# ---- 2장 질문 10개를 평가 세트로(seed)

SEED_TYPES = {
    "q01": "사실", "q02": "사실", "q03": "사실", "q04": "절차",
    "q05": "개정 충돌", "q06": "개정 충돌", "q07": "사실",
    "q08": "절차", "q09": "개정 충돌", "q10": "답 없음",
}


def seed_items(
    questions: list[dict], table: FactTable, docs: dict[str, Doc]
) -> list[EvalItem]:
    """근거 = 사실표 값이 든 문장(새 값과 옛 값 모두)."""
    items = []
    for q in questions:
        evidence = []
        for key in q["facts"] + q["outdated"]:
            fact = table.fact(key)
            doc = docs[fact.doc_id]
            start, _ = locate(doc.text, fact.value)
            evidence.append(sentence_around(doc, start))
        tags = {"type": SEED_TYPES[q["id"]], "style": q["type"],
                "source": "seed", "difficulty": "-"}
        items.append(EvalItem(
            q["id"], q["question"], q["expected"], evidence,
            q["answerable"], tags, q["facts"], q["outdated"],
            q.get("expect"),
        ))
    return items


# ---- 저장·읽기·동결

def to_dict(item: EvalItem) -> dict:
    """비어 있는 칸(group·value·where)은 빼고 쓴다(앞서 만든 파일과
    같게)."""
    row = asdict(item)
    for e in row["evidence"]:
        for key in ("group", "value", "where"):
            if e[key] is None:
                del e[key]
    return row


def from_dict(row: dict) -> EvalItem:
    evidence = [Evidence(**e) for e in row["evidence"]]
    return EvalItem(**(row | {"evidence": evidence}))


def save_items(path: Path, items: list[EvalItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(to_dict(item), ensure_ascii=False) + "\n")


def read_items(path: Path) -> list[EvalItem]:
    lines = path.read_text("utf-8").splitlines()
    return [from_dict(json.loads(line)) for line in lines if line.strip()]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hash(path: Path) -> str:
    return sha256(path.read_text("utf-8"))


def docs_hash(docs: list[Doc]) -> str:
    """문서 묶음이 바뀌면 근거 위치가 어긋난다. 그래서 해시를 남기고
    평가할 때마다 check_docs로 맞춰 본다."""
    return sha256("\n".join(f"{d.id}\n{d.text}" for d in docs))


def counts(items: list[EvalItem]) -> dict:
    by_type: dict[str, int] = {}
    for item in items:
        by_type[item.tags["type"]] = by_type.get(item.tags["type"], 0) + 1
    real = sum(item.tags["style"] == "real" for item in items)
    return {
        "items": len(items),
        "answerable": sum(item.answerable for item in items),
        "unanswerable": sum(not item.answerable for item in items),
        "real_style": real, "by_type": by_type,
    }


def write_evalset(
    name: str, items: list[EvalItem], meta: dict,
    folder: Path = EVALSET_DIR,
) -> Path:
    """<name>.jsonl과 <name>.meta.json을 쓴다. 해시로 동결한다."""
    path = folder / f"{name}.jsonl"
    save_items(path, items)
    meta = {"name": name} | meta | {
        "counts": counts(items), "file_hash": file_hash(path),
    }
    meta_path = folder / f"{name}.meta.json"
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )
    return path


def load_evalset(
    name: str, folder: Path = EVALSET_DIR
) -> tuple[list[EvalItem], dict]:
    """평가 세트와 머리 정보. 동결 뒤 파일이 바뀌었으면 멈춘다."""
    path = folder / f"{name}.jsonl"
    meta_path = folder / f"{name}.meta.json"
    meta = json.loads(meta_path.read_text("utf-8"))
    if file_hash(path) != meta["file_hash"]:
        raise FrozenChangedError(
            f"{path}이 저장할 때와 다릅니다(해시 불일치).\n"
            "  평가 세트 파일은 손으로 고치지 않습니다. 고치려면 검토 "
            f"시트로 고쳐 새 버전 이름(예: {name}.1)으로 동결하세요."
        )
    return read_items(path), meta


def misplaced(items: list[EvalItem], docs: list[Doc]) -> list[str]:
    """근거 인용이 문서의 그 자리(text[start:end])에 없는 문항 id."""
    by_id = {d.id: d for d in docs}
    bad = []
    for item in items:
        for e in item.evidence:
            doc = by_id.get(e.doc_id)
            if doc is None or doc.text[e.start:e.end] != e.quote:
                bad.append(item.id)
                break
    return bad


def check_docs(items: list[EvalItem], meta: dict, docs: list[Doc]) -> None:
    """문서가 만들 때와 같은가. 다르면 어긋난 문항 id를 찍고 멈춘다."""
    same = meta.get("docs_hash") == docs_hash(docs)
    bad = misplaced(items, docs)
    if same and not bad:
        return
    lines = [f"문서가 평가 세트 {meta['name']}을 만들 때와 다릅니다"
             "(문서 해시 불일치)."]
    if bad:
        more = " …" if len(bad) > 10 else ""
        lines.append(f"  근거가 제자리에 없는 문항 {len(bad)}개: "
                     + ", ".join(bad[:10]) + more)
    else:
        lines.append("  근거 문장은 제자리에 있지만 청크·검색 결과가 "
                     "달라집니다.")
    lines.append("  문서를 되돌리거나, 바뀐 문서로 평가 세트를 다시 만들어 "
                 f"새 버전 이름(예: {meta['name']}.1)으로 동결하세요.")
    raise DocsChangedError("\n".join(lines))
