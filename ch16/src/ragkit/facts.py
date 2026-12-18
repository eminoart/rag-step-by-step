"""사실표(data/facts.toml) 읽기와 글 속에서 사실 찾기.

문서 검사(labs.check_docs)와 답 판정(labs.verdict)이 같이 쓴다.
"""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

FACTS_FILE = Path("data/facts.toml")
META_FIELDS = ("number", "effective", "updated", "notice_date")


@dataclass(frozen=True)
class Fact:
    key: str
    doc_id: str
    text: str  # 사람이 쓴 사실 문장
    value: str  # 문서에 글자 그대로 있어야 하는 표현
    also: tuple[str, ...] = ()  # 답 판정 때 같은 뜻으로 받는 표현
    article: str = ""


@dataclass(frozen=True)
class DocSpec:
    id: str
    kind: str
    title: str
    file: str
    meta: dict
    facts: list[Fact] = field(default_factory=list)


@dataclass(frozen=True)
class FactTable:
    docs: list[DocSpec]
    no_answer: list[dict]

    def fact(self, key: str) -> Fact:
        for doc in self.docs:
            for fact in doc.facts:
                if fact.key == key:
                    return fact
        raise KeyError(f"사실표에 없는 키: {key}")


def load_facts(path: Path = FACTS_FILE) -> FactTable:
    data = tomllib.loads(path.read_text("utf-8"))
    docs = []
    for d in data["doc"]:
        facts = [
            Fact(f["key"], d["id"], f["text"], f["value"],
                 tuple(f.get("also", [])), f.get("article", ""))
            for f in d.get("fact", [])
        ]
        meta = {k: d[k] for k in META_FIELDS if k in d}
        docs.append(
            DocSpec(d["id"], d["kind"], d["title"], d["file"], meta, facts)
        )
    return FactTable(docs, data.get("no_answer", []))


def squash(text: str) -> str:
    """띄어쓰기·쉼표·줄바꿈을 지운다("4만 원" = "4만원")."""
    return re.sub(r"[\s,]", "", text).lower()


def contains(text: str, phrase: str) -> bool:
    """phrase가 text에 있는가. 숫자로 시작하면 앞 글자가 숫자가 아니어야
    한다("5일"이 "15일" 속에서 잡히지 않게)."""
    target = squash(phrase)
    guard = r"(?<!\d)" if target[:1].isdigit() else ""
    return re.search(guard + re.escape(target), squash(text)) is not None


def fact_found(text: str, fact: Fact) -> bool:
    """답이나 문서에 이 사실의 표현(value 또는 also)이 있는가."""
    return any(contains(text, p) for p in (fact.value, *fact.also))


def numbers_with_unit(text: str) -> set[str]:
    """숫자와 바로 뒤 한 글자("3영", "30분", "120만"). 조·항 번호,
    '제3자' 같은 낱말, 줄 앞 목록 번호는 뺀다."""
    text = re.sub(r"제\s*\d+\s*[조자]", "", text)
    text = re.sub(r"\d+\s*[항호]", "", text)
    text = re.sub(r"(?m)^\s*\d+\.\s", "", text)
    found = re.findall(r"(\d+(?:[.,]\d+)*)\s*(\S?)", text)
    return {num.replace(",", "") + unit for num, unit in found}
