"""4부 법령 문서(14장): 근로기준법·시행령·시행규칙을 조문 단위로.

data/law-kr/의 세 파일(legalize-kr 사본, 원천 법제처 국가법령정보센터)
에서 본칙 조문만 읽는다. 부칙과 별지 서식은 빼고, 별표는 사본에 본문
없이 첨부 파일 링크만 있어 넣지 못한다(data/law-kr/README.md).

조문 하나 = 문서(Doc) 하나 = 그래프 노드 하나다. 문서 id는 하위 법령이
상위 법령을 부르는 말 그대로 '법:60', '영:30', '규칙:9'(가지조문은
'법:43의2'). 청크는 조문 하나가 기본이고, 길면 항(①②…) 단위로
나눈다. 청크 앞에는 늘 '근로기준법 제60조(연차 유급휴가)' 같은 머리를
붙인다(7장 조항 구조 청킹과 같은 생각).
"""

import re
import sys
from dataclasses import dataclass
from pathlib import Path

from ragkit.chunk import Chunk
from ragkit.parse import Doc

LAW_DIR = Path("data/law-kr")
# 접두 → 파일. 접두는 하위 법령이 상위 법령을 부르는 말('법 제N조')
FILES = {
    "법": "act.md",  # 근로기준법
    "영": "decree.md",  # 근로기준법 시행령
    "규칙": "rule.md",  # 근로기준법 시행규칙
}
CHUNK_MAX = 800  # 이보다 긴 조문은 항 단위로 나눈다(글자 수)
ARTICLE = re.compile(r"^##### 제(\d+)조(?:의(\d+))?\s*(?:\((.*)\))?\s*$")
CHAPTER = re.compile(r"^## (제\d+장.*?)\s*(?:<[^>]*>)?\s*$")
# 개정 이력 표시: '<개정 2018.3.20, 2019.1.15>', '삭제 <2019.1.15>'
HISTORY = re.compile(r"\s*<(?:개정|신설)?\s*[\d.,\s]+>")


@dataclass(frozen=True)
class LawFile:
    prefix: str  # 법 · 영 · 규칙
    title: str  # 근로기준법 시행령
    kind: str  # 법률 · 대통령령 · 고용노동부령
    effective: str  # 시행일자
    mst: str  # 법령MST(국가법령정보센터 버전 번호)
    promulgated: str  # 공포일자
    number: str  # 공포번호
    attachments: dict  # 별표·서식 수


# ---- 파일 읽기

def front_matter(text: str) -> tuple[dict, str]:
    """맨 앞 '---' 사이 머리 정보(위 단계 키만)와 나머지 본문."""
    _, head, body = text.split("---\n", 2)
    info = {}
    for line in head.splitlines():
        found = re.match(r"^(\S+): ?(.*)$", line)
        if found:
            info[found.group(1)] = found.group(2).strip("'\"")
    kinds = re.findall(r"별표구분: (\S+)", head)
    info["첨부"] = {k: kinds.count(k) for k in sorted(set(kinds))}
    return info, body


def law_file(prefix: str, info: dict) -> LawFile:
    return LawFile(prefix, info["제목"], info["법령구분"],
                   info["시행일자"], info["법령MST"], info["공포일자"],
                   info["공포번호"], info["첨부"])


def clean(lines: list[str]) -> str:
    """Markdown 표시와 개정 이력을 지운다. 조문 글자는 바꾸지 않는다."""
    out = []
    for line in lines:
        line = line.replace("**", "")
        line = re.sub(r"\\([.\-*()\[\]])", r"\1", line)
        line = HISTORY.sub("", line).strip()
        if line:
            out.append(line)
    return "\n".join(out)


def articles(prefix: str, body: str, law: LawFile
             ) -> tuple[list[Doc], list[str]]:
    """본칙 조문마다 Doc 하나. '삭제'만 남은 조문은 빼고 id만 돌려준다."""
    main = body.split("\n## 부칙", 1)[0]
    docs, deleted, chapter = [], [], ""
    for block in re.split(r"(?m)^(?=#)", main):
        first, _, rest = block.partition("\n")
        heading = CHAPTER.match(first)
        if heading:
            chapter = heading.group(1)
        found = ARTICLE.match(first)
        if not found:
            continue
        text = clean(rest.splitlines())
        if text == "삭제":
            deleted.append(f"{prefix}:{article_number(found)}")
        else:
            docs.append(make_doc(prefix, law, found, text, chapter))
    return docs, deleted


def article_number(found: re.Match) -> str:
    """id에 쓰는 번호: '60' 또는 가지조문 '43의2'."""
    main, branch = found.group(1), found.group(2)
    return f"{main}의{branch}" if branch else main


def article_label(found: re.Match) -> str:
    """사람이 읽는 번호: '제60조' 또는 '제43조의2'."""
    main, branch = found.group(1), found.group(2)
    return f"제{main}조" + (f"의{branch}" if branch else "")


def make_doc(prefix: str, law: LawFile, found: re.Match, text: str,
             chapter: str) -> Doc:
    label = article_label(found)
    heading = (found.group(3) or "").strip()
    title = f"{law.title} {label}" + (f"({heading})" if heading else "")
    meta = {"law": law.kind, "law_title": law.title, "prefix": prefix,
            "article": label, "heading": heading,
            "effective": law.effective, "chapter": chapter}
    return Doc(f"{prefix}:{article_number(found)}", title, text, meta)


def read_laws(folder: Path = LAW_DIR) -> tuple[list[LawFile], list[Doc]]:
    """세 파일의 머리 정보와 조문 문서들(법 → 영 → 규칙 차례)."""
    if not all((folder / name).exists() for name in FILES.values()):
        sys.exit(f"법령 파일을 찾지 못했습니다: {folder}/\n  프로젝트 "
                 "폴더에서 실행하거나 scripts/fetch_law.py로 받으세요.")
    laws, docs = [], []
    for prefix, name in FILES.items():
        info, body = front_matter((folder / name).read_text("utf-8"))
        law = law_file(prefix, info)
        docs += articles(prefix, body, law)[0]
        laws.append(law)
    return laws, docs


def deleted_articles(folder: Path = LAW_DIR) -> list[str]:
    """본칙에서 '삭제'만 남아 뺀 조문 id."""
    gone = []
    for prefix, name in FILES.items():
        info, body = front_matter((folder / name).read_text("utf-8"))
        gone += articles(prefix, body, law_file(prefix, info))[1]
    return gone


# ---- 청크: 조문 하나, 길면 항 단위

def paragraph_spans(text: str) -> list[tuple[int, int]]:
    """항(①②…)마다 (시작, 끝). 항이 없으면 조문 전체 하나."""
    starts = [0] + [m.start() for m in re.finditer(r"(?m)^[①-⑳]", text)
                    if m.start() > 0]
    ends = starts[1:] + [len(text)]
    return list(zip(starts, ends))


def pack(spans: list[tuple[int, int]], size: int) -> list[tuple]:
    """앞에서부터 size까지 항을 합친다. 항 하나가 넘쳐도 자르지 않는다."""
    packed: list[tuple[int, int]] = []
    for start, end in spans:
        if packed and end - packed[-1][0] <= size:
            packed[-1] = (packed[-1][0], end)
        else:
            packed.append((start, end))
    return packed


def marks_in(text: str) -> str:
    """청크에 든 항 번호: '①~③' 또는 '④', 항이 없으면 ''."""
    found = re.findall(r"(?m)^([①-⑳])", text)
    if not found:
        return ""
    return found[0] if len(found) == 1 else f"{found[0]}~{found[-1]}"


def split_articles(docs: list[Doc], size: int = CHUNK_MAX
                   ) -> list[Chunk]:
    """조문마다 청크. 머리 줄(조문 제목) + 본문 조각."""
    chunks = []
    for doc in docs:
        head = doc.title + "\n"
        spans = [(0, len(doc.text))]
        if len(head) + len(doc.text) > size:
            spans = pack(paragraph_spans(doc.text), size - len(head))
        for start, end in spans:
            piece = doc.text[start:end].rstrip("\n")
            meta = dict(doc.meta, paragraphs=marks_in(piece),
                        section=doc.title)
            chunks.append(Chunk(doc.id, start, start + len(piece),
                                head + piece, meta))
    return chunks


# ---- 목차(평가 세트 합성 때 LLM에게 준다)

def table_of_contents(docs: list[Doc]) -> str:
    """'법:60 근로기준법 제60조(연차 유급휴가)'를 한 줄에 하나씩."""
    return "\n".join(f"{d.id} {d.title}" for d in docs)


def level_of(article_id: str) -> str:
    """'영:30' → '영'."""
    return article_id.split(":", 1)[0]
