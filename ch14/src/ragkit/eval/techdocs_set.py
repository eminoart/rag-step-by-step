"""3부 평가 세트 합성(12장): 4장 절차 ①~⑤를 쿠버네티스 문서로.

① 구간 뽑기(시드 0): 사실·절차는 최신 버전(v1.36) 문서에서, '버전 지정'은
   두 버전에서 내용이 다른 구간에서(다른 버전 같은 문서와 글자 비슷한 정도
   0.7 미만), 답 없음은 주제 근처 문서 + 문서 제목 목록을 준다
② LLM(합성 모델, 4장과 같은 gemini-3.8-flash)이 질문·기대 답·인용
③ 인용 위치는 코드가 원문에서 찾는다(4장 make_evidence)
④ 규칙 필터: 인용 없음·너무 쉬움·숫자 불일치(4장과 같은 기준),
   판 확인(버전 지정은 질문에 그 판이 있어야, 나머지는 없어야), 중복
⑤ 고르기와 사람 검토 시트(기계가 못 거르는 문항만, 7장과 같은 형식)
"""

import difflib
import json
import random
import re
from dataclasses import dataclass, field

from ragkit.eval.evalset import EvalItem, Evidence, locate, make_evidence
from ragkit.eval.evalset import sha256
from ragkit.eval.filters import EASY_OVERLAP, difficulty, lexical_overlap
from ragkit.facts import numbers_with_unit
from ragkit.parse import Doc

SEED = 0
REAL_SHARE = 0.6  # 실제 말투 비율(4장과 같음)
LATEST, OLD = "v1.36", "v1.35"
# 후보 수(약 2.2배를 만들어 필터·고르기에서 버린다)
PLAN = {"사실": 66, "절차": 44, f"버전 {OLD}": 36, f"버전 {LATEST}": 36,
        "답 없음": 40}
# 고를 문항 수: 100문항, 답 없음 18%, 버전 지정 32(약 1/3)
QUOTA = {"사실": 30, "절차": 20, f"버전 {OLD}": 16, f"버전 {LATEST}": 16,
         "답 없음": 18}
DOC_CAP = 2  # 한 문서를 첫 근거로 삼는 문항은 2개까지
# 고르는 순서: 쓸 수 있는 문서가 적은 묶음부터(버전이 바뀐 문서는 30여 개)
ORDER = [f"버전 {OLD}", f"버전 {LATEST}", "절차", "사실", "답 없음"]
CHANGED = 0.7  # 다른 버전 같은 문서 구간과 글자 비슷한 정도가 이 미만
PASSAGE_CHARS = 400
MIN_DOC_CHARS = 800  # 이보다 짧은 문서(용어집 한 줄 등)는 뽑지 않는다
SKIP_SECTIONS = ("contribute/",)  # 문서 기여 안내는 질문을 만들지 않음


@dataclass(frozen=True)
class Task:
    id: str
    type: str  # 사실 · 절차 · 답 없음
    style: str  # demo · real
    doc_id: str
    passage: str
    version: str | None = None  # 버전 지정이면 그 버전


@dataclass
class Candidate:
    task: Task
    question: str = ""
    answer: str = ""
    evidence: list[Evidence] = field(default_factory=list)
    problem: str | None = None
    detail: str = ""


# ---- ① 구간 뽑기

def passages(doc: Doc) -> list[str]:
    """줄을 묶어 400자 이하 구간들로(제목 줄은 뺀다, 4장과 같은 방식)."""
    lines = [ln for ln in doc.text.splitlines()
             if ln.strip() and not ln.startswith("# ")]
    groups, current = [], ""
    for line in lines:
        if current and len(current) + len(line) > PASSAGE_CHARS:
            groups.append(current)
            current = ""
        current += line + "\n"
    if current.strip():
        groups.append(current)
    return [g for g in groups if len(g) >= 120]


def usable(doc: Doc) -> bool:
    number = doc.meta["number"]
    return len(doc.text) >= MIN_DOC_CHARS and \
        not number.startswith(SKIP_SECTIONS)


def changed_passages(docs: dict[str, Doc], version: str
                     ) -> list[tuple[str, str]]:
    """version 버전에만 있는 내용: 다른 버전 같은 문서에 글자 그대로 없고
    가장 비슷한 구간과도 CHANGED 미만인 구간. [(문서 id, 구간)]"""
    other = OLD if version == LATEST else LATEST
    found = []
    for doc in docs.values():
        if doc.meta["version"] != version or not usable(doc):
            continue
        twin = docs.get(f"{other}/{doc.meta['number']}")
        if twin is not None and twin.text == doc.text:
            continue
        flat_twin = " ".join(twin.text.split()) if twin else ""
        theirs = passages(twin) if twin else []
        for part in passages(doc):
            if " ".join(part.split()) in flat_twin:
                continue
            near = max((difflib.SequenceMatcher(None, part, t).ratio()
                        for t in theirs), default=0.0)
            if near < CHANGED:
                found.append((doc.id, part))
    return found


def sample_tasks(docs: dict[str, Doc], seed: int = SEED) -> list[Task]:
    rng = random.Random(seed)
    latest = [d for d in docs.values()
              if d.meta["version"] == LATEST and usable(d)]
    commands = [d for d in latest if "```" in d.text]
    jobs = []
    for kind, pool in (("사실", latest), ("절차", commands)):
        for doc in spread(rng, pool, PLAN[kind]):
            jobs.append((kind, doc.id, rng.choice(passages(doc)), None))
    for version in (OLD, LATEST):
        parts = changed_passages(docs, version)
        for doc_id, part in spread(rng, parts, PLAN[f"버전 {version}"]):
            jobs.append(("사실", doc_id, part, version))
    for doc in spread(rng, latest, PLAN["답 없음"]):
        jobs.append(("답 없음", doc.id, rng.choice(passages(doc)), None))
    return [Task(f"k{n:03d}", kind, style(rng), doc_id, part, version)
            for n, (kind, doc_id, part, version) in enumerate(jobs, 1)]


def style(rng: random.Random) -> str:
    return "real" if rng.random() < REAL_SHARE else "demo"


def spread(rng: random.Random, pool: list, count: int) -> list:
    """섞어서 한 바퀴씩 돈다(같은 것이 몰리지 않게)."""
    order = []
    while len(order) < count:
        batch = pool[:]
        rng.shuffle(batch)
        order += batch
    return order[:count]


# ---- ② LLM에게 줄 글

SYSTEM = (
    "당신은 쿠버네티스 한국어 문서로 답하는 기술 문서 챗봇을 시험할 평가 "
    "질문을 만드는 사람입니다. 주어진 문서만 근거로 씁니다."
)
TYPES = {
    "사실": "문서에 적힌 사실 하나(필드·기본값·동작·조건·제약)를 묻는다.",
    "절차": "무엇을 어떤 명령·설정 파일로, 어떤 순서로 하는지 묻는다.",
    "버전": "질문에 쿠버네티스 판 '{v}'를 꼭 넣는다(예: '{v}에서', "
            "'쿠버네티스 {n} 문서 기준'). 이 내용은 다른 판 문서에서 "
            "바뀌었거나 빠졌다. 질문은 이 판 문서의 내용을 묻는다.",
    "답 없음": "쿠버네티스를 쓰는 개발자가 물을 법하지만 아래 문서 제목 "
              "목록 어디에도 답이 없을 질문(다른 도구·클라우드 요금·"
              "회사 사정 등). 문서에 있는 내용의 숫자만 바꾼 질문은 "
              "안 된다. 질문에 쿠버네티스 판 번호를 넣지 않는다.",
}
STYLES = {
    "demo": "문서에 나오는 용어로 또박또박 쓴 질문"
            "(예: '초기화 컨테이너는 어떤 순서로 실행되나요?').",
    "real": "개발자가 사내 메신저에 치듯 짧은 구어체. 자기 상황이나 "
            "오류를 섞고, 문서 문장을 그대로 베끼지 않는다"
            "(예: '파드가 Init에서 안 넘어가는데 이거 순서 있어요?').",
}
RULES = """\
- 인용(quote)은 [문서]의 글을 한 글자도 바꾸지 않고 복사한 연속된 한두 문장.
  요약하거나 '…'로 줄이지 않는다. 코드 블록 줄도 그대로 복사한다.
- 기대 답(answer)은 인용만으로 알 수 있는 내용을 한두 문장으로. 인용에 없는
  숫자를 쓰지 않는다. 답 없음이면 '문서에 없음'으로 시작한다.
- 질문에 정답을 넣지 않는다. 버전 지정이 아니면 판 번호(1.35·1.36)를
  질문에 넣지 않는다.
- JSON 하나만 출력한다:
  {"question": "...", "answer": "...", "quotes": ["..."]}
  답 없음이면 quotes는 빈 목록이다."""


def build_prompt(task: Task, docs: dict[str, Doc], titles: str) -> str:
    doc = docs[task.doc_id]
    if task.version:
        rule = TYPES["버전"].format(v=task.version,
                                   n=task.version.lstrip("v"))
        kind = f"버전 지정({task.version})"
    else:
        rule, kind = TYPES[task.type], task.type
    lines = [f"[유형] {kind}: {rule}", f"[말투] {STYLES[task.style]}"]
    if task.type == "답 없음":
        lines.append("[가까운 문서: 여기 답이 있는 질문은 안 된다]\n"
                     f"{doc.title}\n{task.passage.strip()}")
        lines.append(f"[문서 제목 목록]\n{titles}")
    else:
        lines.append(f"[문서] {doc.title} ({doc.meta['version']})\n"
                     f"{task.passage.strip()}")
    lines.append(f"[규칙]\n{RULES}")
    return "\n".join(lines)


def title_list(docs: dict[str, Doc]) -> str:
    names = sorted({d.title for d in docs.values()
                    if d.meta["version"] == LATEST})
    return ", ".join(names)


def prompt_hash() -> str:
    parts = [SYSTEM, RULES, json.dumps([TYPES, STYLES], ensure_ascii=False)]
    return sha256("\n".join(parts))


# ---- ②·③ 합성과 인용 위치

def synthesize(llm, tasks: list[Task], docs: dict[str, Doc]
               ) -> list[Candidate]:
    titles = title_list(docs)
    return [parse(t, llm.generate(build_prompt(t, docs, titles),
                                  system=SYSTEM).text, docs)
            for t in tasks]


def parse(task: Task, text: str, docs: dict[str, Doc]) -> Candidate:
    cand = Candidate(task)
    try:
        data = json.loads(text)
        cand.question = data["question"].strip()
        cand.answer = data["answer"].strip()
        quotes = [str(q) for q in data["quotes"]]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
        return cand
    if task.type == "답 없음":
        if quotes:
            cand.problem = "형식 오류"
        return cand
    for quote in quotes:
        found = make_evidence(docs[task.doc_id], quote)
        if found is None:
            cand.problem = "① 인용이 원문에 없음"
            return cand
        cand.evidence.append(found)
    if not cand.evidence:
        cand.problem = "① 인용 없음"
    return cand


# ---- ④ 규칙 필터

def stray_numbers(cand: Candidate) -> set[str]:
    """기대 답에만 있고 인용에는 없는 숫자(버전 번호는 봐준다)."""
    known = set()
    for e in cand.evidence:
        known |= numbers_with_unit(e.quote)
    answer = re.sub(r"[vV]?1\.3[56]", "", cand.answer)
    return numbers_with_unit(answer) - known


def rule_check(cand: Candidate, version_of) -> None:
    """버전 확인 → 너무 쉬움 → 숫자 불일치(앞에서 걸리면 멈춤)."""
    if cand.problem:
        return
    asked = version_of(cand.question)
    if cand.task.version and asked != cand.task.version:
        cand.problem = "판 확인: 질문에 판 없음"
        return
    if not cand.task.version and asked:
        cand.problem, cand.detail = "판 확인: 질문에 판이 들어감", asked
        return
    if not cand.evidence:
        return
    score = lexical_overlap(cand.question, [e.quote for e in cand.evidence])
    if score >= EASY_OVERLAP:
        cand.problem, cand.detail = "② 너무 쉬움", f"겹침 {score:.2f}"
    elif stray_numbers(cand):
        cand.problem = "④ 숫자 불일치"
        cand.detail = "답에만 있는 숫자 " + ", ".join(
            sorted(stray_numbers(cand)))


def to_item(cand: Candidate) -> EvalItem:
    t = cand.task
    tags = {"type": t.type, "style": t.style, "source": "synth",
            "difficulty": difficulty(cand), "version": t.version}
    return EvalItem(t.id, cand.question, cand.answer, cand.evidence,
                    t.type != "답 없음", tags)


def group_of(item: EvalItem) -> str:
    version = item.tags.get("version")
    return f"버전 {version}" if version else item.tags["type"]


# ---- ⑤ 고르기와 사람이 볼 까닭

def select(items: list[EvalItem]) -> tuple[list, list]:
    """묶음마다 QUOTA만큼(실제 말투 먼저 60%), 한 문서 2개까지."""
    per_doc: dict[str, int] = {}
    chosen, reserve = [], []
    for group in ORDER:
        count = QUOTA[group]
        pool = [i for i in items if group_of(i) == group]
        picked = []
        for want_real in (True, None):
            limit = round(count * REAL_SHARE) if want_real else count
            for item in pool:
                if len(picked) >= limit:
                    break
                real = item.tags["style"] == "real"
                if item in picked or (want_real and not real):
                    continue
                doc = item.evidence[0].doc_id if item.evidence else \
                    item.id
                if per_doc.get(doc, 0) >= DOC_CAP:
                    continue
                picked.append(item)
                per_doc[doc] = per_doc.get(doc, 0) + 1
        chosen += picked
        reserve += [i for i in pool if i not in picked][:3]
    chosen.sort(key=lambda i: i.id)
    return chosen, reserve


def review_flags(item: EvalItem, docs: dict[str, Doc],
                 rng: random.Random) -> list[str]:
    """사람이 볼 까닭. 없으면 기계 검사를 통과해 자동으로 남는다."""
    flags = []
    if not item.answerable:
        flags.append("답 없음: 정말 문서 어디에도 답이 없나")
    version = item.tags.get("version")
    if version:
        other = OLD if version == LATEST else LATEST
        number = item.evidence[0].doc_id.split("/", 1)[1]
        twin = docs.get(f"{other}/{number}")
        if twin and any(locate(twin.text, e.quote) for e in item.evidence):
            flags.append(f"판 차이: {other} 문서에도 같은 근거 문장")
        elif rng.random() < 0.25:
            flags.append("판 표본: 다른 판에서 정말 바뀌었나")
    elif item.answerable and rng.random() < 0.08:
        flags.append("표본: 무작위 점검")
    return flags
