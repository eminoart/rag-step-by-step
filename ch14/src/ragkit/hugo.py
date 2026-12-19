"""3부 문서 읽기(12장): Hugo Markdown을 사람이 보는 글에 가깝게.

쿠버네티스 문서는 Hugo로 사이트를 만든다. 원문 .md에는 앞머리
(--- 사이의 title 등)와 숏코드({{< note >}} 같은 틀)가 섞여 있다.
숏코드를 그대로 임베딩하면 틀 글자가 청크마다 들어가므로, 사이트가
그려 주는 글에 가깝게 바꾼다(자주 쓰는 것만, 나머지는 틀만 지운다).

문서 id는 '<버전>/<경로>'(예: v1.36/concepts/workloads/pods/_index).
같은 경로가 두 버전에 있으면 이전 버전은 superseded(7장 mark_versions).
"""

import re
from pathlib import Path

from ragkit.parse import Doc, mark_versions

# 버전마다 사이트 설정(hugo.toml의 version·githubbranch·latest, 2026-12-15)
SITE = {
    "v1.35": {"version": "v1.35", "patch": "1.35.8", "latest": "v1.37"},
    "v1.36": {"version": "v1.36", "patch": "1.36.4", "latest": "v1.37"},
}
# 한국어 사이트가 쓰는 말(i18n/ko/ko.toml)
HEADINGS = {"whatsnext": "다음 내용", "prerequisites": "시작하기 전에",
            "objectives": "목적", "cleanup": "정리하기"}
CALLOUTS = {"note": "참고:", "caution": "주의:", "warning": "경고:"}
VERSION_CHECK = "버전 확인을 위해서, 다음 커맨드를 실행 `kubectl version`."
DROP_BLOCKS = ("comment", "mermaid")  # 안의 글까지 지운다

SHORTCODE = re.compile(r"\{\{([<%])\s*(/?)\s*([\w-]+)(.*?)\s*[>%]\}\}",
                       re.S)
ARG = re.compile(r'(\w+)="([^"]*)"|"([^"]*)"|(\S+)')
LINK = re.compile(r"\[([^\]]+)\]\([^)\s]+\)")  # [글](주소) → 글
HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
HEAD_ID = re.compile(r"^(#.*?)\s*\{#[\w.-]+\}\s*$", re.M)  # {#id}
DOUBLE_HEAD = re.compile(r"^(#{1,6}) ## ", re.M)  # '## {{% heading %}}'


def read_k8s(root: Path, versions: tuple[str, ...] = tuple(SITE)
             ) -> list[Doc]:
    """root/<버전>/**/*.md를 모두 읽는다(경로 차례)."""
    docs = []
    for version in versions:
        folder = root / version
        for path in sorted(folder.rglob("*.md")):
            rel = path.relative_to(folder).with_suffix("").as_posix()
            docs.append(read_page(path, version, rel))
    return mark_versions(docs)


def read_page(path: Path, version: str, rel: str) -> Doc:
    front, body = split_front(path.read_text("utf-8"))
    title = front.get("title", rel)
    text = f"# {title}\n\n" + render(body, version, front)
    meta = {"number": rel, "version": version, "format": "md",
            "effective": version}  # 버전 이름 순서 = 새것 순서
    return Doc(f"{version}/{rel}", title, text, meta)


def split_front(text: str) -> tuple[dict, str]:
    """맨 위 --- 사이의 'key: 값' 줄만 읽는다(목록·중첩은 건너뜀)."""
    if not text.startswith("---"):
        return {}, text
    head, sep, body = text[3:].partition("\n---")
    if not sep:
        return {}, text
    front = {}
    for line in head.splitlines():
        key, colon, value = line.partition(":")
        if colon and key and not key.startswith((" ", "#", "-")):
            front[key.strip()] = value.strip().strip("\"'")
    return front, body.split("\n", 1)[1] if "\n" in body else ""


def render(body: str, version: str, front: dict) -> str:
    """숏코드·HTML 주석·링크 주소를 지우거나 글로 바꾼다."""
    for name in DROP_BLOCKS:
        body = re.sub(r"\{\{[<%]\s*" + name + r"\s*[>%]\}\}.*?"
                      r"\{\{[<%]\s*/" + name + r"\s*[>%]\}\}",
                      "", body, flags=re.S)
    body = HTML_COMMENT.sub("", body)
    site = SITE[version]

    def one(match: re.Match) -> str:
        closing, name, raw = match.group(2), match.group(3), match.group(4)
        if closing:
            return ""
        return shortcode(name, args(raw), site, front)

    body = SHORTCODE.sub(one, body)
    body = DOUBLE_HEAD.sub(r"\1 ", body)
    body = HEAD_ID.sub(r"\1", body)
    body = LINK.sub(r"\1", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip() + "\n"


def args(raw: str) -> dict:
    """'text="파드" term_id="pod"' → {'text': '파드', ...},
    이름 없는 인자는 0, 1, … 번호로."""
    found, n = {}, 0
    for key, value, quoted, bare in ARG.findall(raw):
        if key:
            found[key] = value
        else:
            found[n] = quoted or bare
            n += 1
    return found


def shortcode(name: str, a: dict, site: dict, front: dict) -> str:
    if name == "glossary_tooltip":
        return a.get("text") or a.get("term_id", "")
    if name == "heading":
        return f"## {HEADINGS.get(a.get(0), a.get(0, ''))}"
    if name in CALLOUTS:
        return CALLOUTS[name] + " "
    if name == "feature-state":
        return feature_state(a)
    if name == "skew":
        return skew(a, site)
    if name == "param" and a.get(0) == "version":
        return site["version"]
    if name == "version-check":
        return version_check(front)
    if name in ("codenew", "code_sample"):
        return f"(예제 파일: {a.get('file', '')})"
    if name == "tab":
        return f"{a.get('name', '')}:\n"
    return ""  # include·tabs·table 등은 틀만 지운다


def feature_state(a: dict) -> str:
    if "for_k8s_version" in a:
        return (f"기능 상태: Kubernetes {a['for_k8s_version']} "
                f"[{a.get('state', '')}]")
    return f"기능 상태: 기능 게이트 {a.get('feature_gate_name', '')}"


def skew(a: dict, site: dict) -> str:
    """Hugo skew 숏코드(layouts/shortcodes/skew.html)의 버전 계산."""
    current = site["version"].lstrip("v")
    latest = site["latest"].lstrip("v")
    major, cur_minor = current.split(".")
    lat_minor = int(latest.split(".")[1])
    what = a.get(0)
    if what == "currentVersion":
        return current
    if what == "currentPatchVersion":
        return site["patch"]
    if what == "currentVersionAddMinor":
        sep = a.get(2) or "."
        return f"{major}{sep}{int(cur_minor) + int(a.get(1, 0))}"
    if what == "latestVersion":
        return latest
    if what == "latestVersionAddMinor":
        sep = a.get(2) or "."
        return f"{major}{sep}{lat_minor + int(a.get(1, 0))}"
    steps = {"nextMinorVersion": 1, "prevMinorVersion": -1,
             "oldestMinorVersion": -2}
    return f"{major}.{lat_minor + steps.get(what, 0)}"


def version_check(front: dict) -> str:
    need = front.get("min-kubernetes-server-version")
    if not need:
        return VERSION_CHECK
    return (f"쿠버네티스 서버의 버전은 다음과 같거나 더 높아야 함. "
            f"버전: {need}. {VERSION_CHECK}")
