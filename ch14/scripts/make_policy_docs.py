"""1부 문서 36개의 초안을 사실표로 만든다(예제 개발자용, 독자는 안 돌려도 됨).

uv run python scripts/make_policy_docs.py            # 전부
uv run python scripts/make_policy_docs.py reg-03 ... # 일부만

- 사실표 data/facts.toml의 숫자·날짜·조항을 gemini-3.8-flash에 주고
  문서 초안을 받는다. 응답은 cache/ch02-make-docs.jsonl에 남으므로
  다시 돌리면 키 없이 같은 문서가 나온다.
- 대조에 걸린 문서는 사실표에 attempt = 1처럼 적고 다시 만든다.
- draft = "hand"인 문서(1장 샘플 leave.md)는 건드리지 않는다.
- 끝나면 uv run python -m ragkit.labs.check_docs로 대조한다.
- 문서 36개는 저장소에 있으니 다시 만들 필요가 없다. 캐시 없이
  다시 만들면 문장이 달라져 2장의 청크·점수·판정이 모두 바뀐다.
"""

import html
import re
import sys
import tomllib
from pathlib import Path

from ragkit.cache import CachedLLM
from ragkit.config import CACHE_DIR, JUDGE_MODEL, LOG_DIR
from ragkit.cost import CostLog
from ragkit.llm import GeminiLLM

DATA_DIR = Path("data")
SYNTHETIC = (
    "책 예제를 위해 만든 가상의 회사 윤슬웍스 문서. "
    "실제 회사·법령 해석과 관계없음."
)
SYSTEM = (
    "당신은 가상의 B2B SaaS 회사 윤슬웍스(직원 약 300명)의 "
    "사내 문서 담당자입니다. 한국어 사내 문서를 Markdown으로 씁니다."
)
SHAPES = {
    "규정": (
        "700~1,100자. 첫 줄 '# 제목', 다음에 '- 문서 번호: …', "
        "'- 시행일: …', '- 담당: …' 세 줄. 본문은 '## 제1조 (목적)'처럼 "
        "조마다 제목을 달고, 항은 '1.' 번호 목록으로 쓴다."
    ),
    "온보딩": (
        "500~800자. 첫 줄 '# 제목', 다음 줄 '- 마지막 수정: …'. "
        "소제목(##)과 글머리표(-) 목록으로 신입이 따라 하기 쉽게 "
        "쓴다. 조 번호는 쓰지 않는다."
    ),
    "FAQ": (
        "600~900자. 첫 줄 '# 제목', 다음 줄 '- 마지막 수정: …'. "
        "질문은 '## Q. …' 소제목, 답은 그 아래 두세 문장으로 쓴다."
    ),
    "개정 공지": (
        "300~500자. 첫 줄 '# [공지] 제목', 다음에 '- 공지일: …', "
        "'- 시행일: …', '- 담당: …' 세 줄. 본문은 '## 무엇이 바뀌나요', "
        "'## 언제부터인가요', '## 그대로인 것' 소제목."
    ),
}
RULES = """\
- 아래 [사실]은 하나도 빠뜨리지 않는다. 문장은 문서 말투(규정은 '~한다',
  그 밖은 '~합니다')에 맞게 자연스럽게 고쳐 쓰되, → 뒤 작은따옴표 안
  표현은 글자 그대로 넣는다.
- [사실]에 없는 숫자(금액·날짜·기간·횟수·인원·비율)는 새로 만들지 않는다.
  조 번호와 목록 번호만 예외다. 날짜는 주어진 형식(YYYY-MM-DD) 그대로 쓴다.
- 실존 회사·서비스·법령 이름, 사람 이름, 전화번호, 주소는 쓰지 않는다.
- '가상', '예시', '샘플' 같은 안내 문구는 넣지 않는다.
- 표·코드 블록·HTML은 쓰지 않는다. 문서 본문만 출력한다."""


def build_prompt(doc: dict) -> str:
    lines = [f"[문서 종류] {doc['kind']}", f"[제목] {doc['title']}"]
    for key, label in [("number", "문서 번호"), ("notice_date", "공지일"),
                       ("effective", "시행일"), ("updated", "마지막 수정"),
                       ("owner", "담당")]:
        if key in doc:
            lines.append(f"[{label}] {doc[key]}")
    lines.append(f"[다룰 내용] {doc['outline']}")
    lines.append(f"[형식] {SHAPES[doc['kind']]}")
    lines.append("[사실]")
    for fact in doc.get("fact", []):
        where = f"({fact['article']}) " if "article" in fact else ""
        lines.append(f"- {where}{fact['text']} → '{fact['value']}'")
    lines.append(f"[규칙]\n{RULES}")
    return "\n".join(lines)


def clean(markdown: str) -> str:
    """모델이 감싼 코드 펜스와 굵은 글씨 표시를 걷어 낸다."""
    text = re.sub(r"^```\w*\n|\n```\s*$", "", markdown.strip())
    return text.replace("**", "").strip() + "\n"


def to_markdown_file(doc: dict, body: str) -> str:
    head = [
        "---", f"id: {doc['id']}", f"title: {doc['title']}",
        f"kind: {doc['kind']}", f"draft: {doc_draft(doc)}",
        f"synthetic: {SYNTHETIC}", "---", "",
    ]
    return "\n".join(head) + "\n" + body


def to_wiki_html(doc: dict, body: str) -> str:
    """Markdown 초안을 사내 위키에서 내보낸 HTML 모양으로 바꾼다."""
    out, in_list = [], False
    for line in body.splitlines():
        item = re.match(r"^(?:-|\d+\.)\s+(.*)", line)
        if item and not in_list:
            out.append("<ul>")
            in_list = True
        if not item and in_list:
            out.append("</ul>")
            in_list = False
        if item:
            out.append(f"  <li>{html.escape(item.group(1))}</li>")
        elif line.startswith("#"):
            level = len(line) - len(line.lstrip("#"))
            text = html.escape(line.lstrip("#").strip())
            out.append(f"<h{level}>{text}</h{level}>")
        elif line.strip():
            out.append(f"<p>{html.escape(line.strip())}</p>")
    if in_list:
        out.append("</ul>")
    meta = {"doc-id": doc["id"], "doc-title": doc["title"],
            "kind": doc["kind"], "draft": doc_draft(doc),
            "synthetic": SYNTHETIC}
    metas = "\n".join(
        f'<meta name="{k}" content="{html.escape(v)}">'
        for k, v in meta.items()
    )
    return (
        '<!DOCTYPE html>\n<html lang="ko">\n<head>\n'
        f'<meta charset="utf-8">\n{metas}\n'
        f"<title>{html.escape(doc['title'])}</title>\n</head>\n<body>\n"
        f"<nav>위키 홈 › {html.escape(doc['owner'])} › "
        f"{html.escape(doc['title'])}</nav>\n<main>\n"
        + "\n".join(out)
        + "\n</main>\n<footer>사내 위키에서 내보낸 문서</footer>\n"
        "</body>\n</html>\n"
    )


def doc_draft(doc: dict) -> str:
    return doc.get("draft", JUDGE_MODEL)


def main() -> None:
    only = set(sys.argv[1:])
    table = tomllib.loads((DATA_DIR / "facts.toml").read_text("utf-8"))
    costs = CostLog(LOG_DIR / "costs.jsonl")
    # 문서 쓰기는 답변 모델보다 강한 모델로. 생각은 낮게(비용)
    writer = GeminiLLM(
        JUDGE_MODEL, gen_config={"thinking_config": {"thinking_level": "low"}}
    )
    llm = CachedLLM(writer, CACHE_DIR / "ch02-make-docs.jsonl", costs)
    for doc in table["doc"]:
        if doc.get("draft") == "hand" or (only and doc["id"] not in only):
            continue
        result = llm.generate(
            build_prompt(doc), system=SYSTEM, attempt=doc.get("attempt", 0)
        )
        body = clean(result.text)
        path = DATA_DIR / doc["file"]
        if path.suffix == ".html":
            path.write_text(to_wiki_html(doc, body), "utf-8")
        else:
            path.write_text(to_markdown_file(doc, body), "utf-8")
        print(f"{doc['id']}  {len(body):>5}자  {result.finish_reason}  "
              f"{path}")
    s = costs.summary()
    print(f"[비용] API {s['api_calls']}회, 캐시 {s['cache_hits']}회, "
          f"입력 {s['input_tokens']}, 출력 {s['output_tokens']} 토큰, "
          f"추정 ${s['usd']:.6f}")


if __name__ == "__main__":
    main()
