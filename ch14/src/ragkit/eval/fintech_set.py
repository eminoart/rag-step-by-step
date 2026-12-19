"""2부 평가 세트 fintech-v1(7장): 4장 절차를 핀테크 문서로 다시.

① 사실 뽑기(시드 0): 사실표에서 유형마다 고르게
② LLM 합성(4장과 같은 모델): 질문·기대 답만 받는다
③ 사실표 자동 검산: 기대 답에 사실 값이 그대로 있나, 숫자가 사실·청크
   밖에서 오지 않았나, 너무 쉽지 않나, 앞 질문과 겹치지 않나(4장 필터)
④ 고르기: 유형별 몫, 실제 말투 먼저
⑤ 사람 검토: 기계가 못 거르는 문항만(옛 값 충돌·다중 홉·답 없음 근처
   주제·검산 경고) → ⑥ 동결
근거는 '문서 id + 조항 또는 표·행 + 값'(값 근거). 파서마다 글자 위치가
달라져서, 청크가 같은 문서이고 그 값을 담으면 찾은 것으로 본다.
"""

import hashlib
import json
import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from ragkit.eval.evalset import EvalItem, Evidence, sha256
from ragkit.eval.filters import date_words, lexical_overlap
from ragkit.eval.synth import REAL_SHARE, Candidate, Task
from ragkit.facts import contains, numbers_with_unit
from ragkit.parse import Doc

SEED = 0
# 유형마다 만들 후보 수(고를 몫의 약 1.6~2배)
PLAN = {"표 근거": 40, "조항 번호": 18, "개정 충돌": 16, "사실": 36,
        "답 없음": 22}
QUOTA = {"표 근거": 24, "조항 번호": 10, "개정 충돌": 10, "사실": 22,
         "답 없음": 14}  # 답 있음 66 + 답 없음 14 = 80
FIXED_NO_ANSWER = 2  # 사실표의 답 없음 주제(펀드·보험·주택담보대출)마다
DOC_CAP = 3  # 한 문서를 근거로 삼는 문항은 3개까지
EASY_OVERLAP = 0.6  # 4장과 같은 값
# 표 값·바뀐 값을 묻는 질문은 상품명·기간을 그대로 쓸 수밖에 없어
# '너무 쉬움'을 보지 않는다
NO_EASY = ("표 근거", "개정 충돌")
PASSAGE_CHARS = 400


@dataclass(frozen=True)
class FinTask(Task):
    keys: tuple[str, ...] = ()  # 사실 키(개정 충돌은 지금 값, 옛 값)


@dataclass
class Checked:
    """검산 결과: 통과 못 하면 problem, 사람이 볼 까닭은 flags."""

    cand: Candidate
    item: EvalItem | None = None
    flags: list[str] = field(default_factory=list)


# ---- 사실표(2부 칸까지 그대로 읽는다)

def load_fin_facts(path: Path) -> tuple[dict, list[dict], dict]:
    """(문서 id → 문서 칸, 사실 목록(문서 id 포함), 표 전체)."""
    data = tomllib.loads(path.read_text("utf-8"))
    docs = {d["id"]: d for d in data["doc"]}
    FIN_DOCS.update(docs)
    facts = [f | {"doc_id": d["id"]} for d in data["doc"]
             for f in d.get("fact", [])]
    return docs, facts, data


def where(fact: dict) -> str:
    """사람이 읽는 위치: '표 1 · 여울 정기예금 · 6개월 · 최고 금리'."""
    if fact.get("table"):
        parts = [fact["table"], fact.get("row", ""), fact.get("col", "")]
        return " · ".join(p for p in parts if p)
    return fact.get("article", "")


def passage(doc: Doc, value: str) -> tuple[int, int, str]:
    """값이 든 줄과 앞뒤 줄(400자 이하). (시작, 끝, 글)."""
    lines = doc.text.splitlines(keepends=True)
    starts = [sum(len(x) for x in lines[:n]) for n in range(len(lines))]
    hit = next(n for n, ln in enumerate(lines) if contains(ln, value))
    first = last = hit

    def size(a: int, b: int) -> int:
        return starts[b] + len(lines[b]) - starts[a]

    grew = True
    while grew:  # 위아래로 한 줄씩 넓힌다
        grew = False
        if first > 0 and size(first - 1, last) <= PASSAGE_CHARS:
            first, grew = first - 1, True
        if last + 1 < len(lines) and size(first, last + 1) <= PASSAGE_CHARS:
            last, grew = last + 1, True
    start, end = starts[first], starts[last] + len(lines[last])
    return start, end, doc.text[start:end]


def value_evidence(fact: dict, doc: Doc) -> Evidence:
    """값 근거: 위치는 기준 파싱(표는 행 문장) 글에서 값이 든 줄."""
    lines = doc.text.splitlines(keepends=True)
    pos = 0
    for line in lines:
        if contains(line, fact["value"]):
            text = line.strip()
            start = pos + line.index(text[:1]) if text else pos
            return Evidence(doc.id, start, start + len(text), text,
                            value=fact["value"], where=where(fact))
        pos += len(line)
    raise ValueError(f"{fact['key']}: 값을 문서에서 못 찾음")


# ---- ① 사실 뽑기

def current(facts: list[dict], fin_docs: dict) -> list[dict]:
    """이전 버전 문서·옛 값을 뺀 지금 사실."""
    return [f for f in facts if f.get("status") != "superseded"
            and fin_docs[f["doc_id"]].get("status") != "superseded"]


def pools(facts: list[dict], fin_docs: dict) -> dict[str, list]:
    by_key = {f["key"]: f for f in facts}
    # 옛 값이 있는 지금 값은 '개정 충돌'에만 쓴다(같은 질문이 두 번 나와서)
    changed = {f["superseded_by"] for f in facts
               if f.get("status") == "superseded"}
    now = [f for f in current(facts, fin_docs) if f["key"] not in changed]
    table = [f for f in now if f.get("table")]
    article = [f for f in now if not f.get("table")
               and fin_docs[f["doc_id"]]["kind"] in ("약관", "특약")
               and f.get("article", "").startswith("제")]
    used = {f["key"] for f in table + article}
    conflict = [(by_key[f["superseded_by"]], f) for f in facts
                if f.get("status") == "superseded"]
    plain = [f for f in now if f["key"] not in used]
    return {"표 근거": table, "조항 번호": article, "개정 충돌": conflict,
            "사실": plain}


def spread(rng: random.Random, facts: list, count: int,
           doc_of=lambda f: f["doc_id"]) -> list:
    """문서를 섞어 한 바퀴씩 돌며 문서마다 하나씩(한 문서에 몰리지 않게)."""
    by_doc: dict[str, list] = {}
    for f in facts:
        by_doc.setdefault(doc_of(f), []).append(f)
    for group in by_doc.values():
        rng.shuffle(group)
    order = []
    while len(order) < count and any(by_doc.values()):
        ids = sorted(by_doc)
        rng.shuffle(ids)
        for doc_id in ids:
            if by_doc[doc_id] and len(order) < count:
                order.append(by_doc[doc_id].pop())
    return order


def sample_tasks(docs: dict[str, Doc], facts: list[dict], fin_docs: dict,
                 no_answer: list[dict], seed: int = SEED) -> list[FinTask]:
    rng = random.Random(seed)
    groups = pools(facts, fin_docs)

    def style() -> str:
        return "real" if rng.random() < REAL_SHARE else "demo"

    jobs = []
    for kind in ("표 근거", "조항 번호", "사실"):
        for f in spread(rng, groups[kind], PLAN[kind]):
            jobs.append((kind, style(), (f,), ""))
    pairs = spread(rng, groups["개정 충돌"], PLAN["개정 충돌"],
                   doc_of=lambda p: p[0]["doc_id"])
    for now, old in pairs:
        jobs.append(("개정 충돌", style(), (now, old), ""))
    for hint, near in no_answer_hints(rng, docs, no_answer):
        jobs.append(("답 없음", style(), (), (hint, near)))
    tasks = []
    for n, (kind, sty, fs, hint) in enumerate(jobs, 1):
        texts = [(f["doc_id"], passage(docs[f["doc_id"]], f["value"])[2])
                 for f in fs]
        if kind == "답 없음":
            hint, near = hint
            texts = [(d, docs[d].text) for d in near]
        tasks.append(FinTask(f"f{n:03d}", kind, sty, texts, hint,
                             tuple(f["key"] for f in fs)))
    return tasks


def no_answer_hints(rng, docs: dict[str, Doc], topics: list[dict]):
    """사실표의 답 없음 주제(문서 없이) + 문서 주제 '근처'(그 문서도 줌)."""
    fixed = [(f"주제: {t['topic']}", []) for t in topics
             for _ in range(FIXED_NO_ANSWER)]
    count = PLAN["답 없음"] - len(fixed)
    near = spread(rng, [{"doc_id": d} for d in docs
                        if docs[d].meta.get("status") == "current"], count)
    return fixed + [(f"주제 근처: {docs[d['doc_id']].title}",
                     [d["doc_id"]]) for d in near]


# ---- ② LLM에게 줄 글

SYSTEM = (
    "당신은 가상 핀테크 회사 여울페이의 고객 상담 챗봇을 시험할 평가 "
    "질문을 만드는 사람입니다. 주어진 사실과 문서 조각만 근거로 씁니다."
)
TYPES = {
    "표 근거": "표의 한 칸(상품·기간·구간에 맞는 금리·수수료·한도 같은 "
              "값)을 묻는다.",
    "조항 번호": "약관·특약 조항의 내용을 묻는다. 질문에 문서 이름과 "
                "조항 번호(예: '정기예금 특약 제6조')를 넣는다.",
    "사실": "문서에 적힌 사실 하나(조건·기간·방법·대상)를 묻는다.",
    "개정 충돌": "값이 바뀐 내용을 지금 기준으로 묻는다. 기대 답은 "
                "[지금 값]만 쓴다([예전 값]과 바뀐 날짜는 쓰지 않는다).",
    "답 없음": "고객이 물을 법하지만 아래 문서 목록 어디에도 답이 없는 "
              "질문. 문서에 있는 내용의 숫자만 바꾼 질문은 안 된다.",
}
STYLES = {
    "demo": "문서 용어로 또박또박 쓴 질문"
            "(예: '여울 정기예금 12개월의 기본금리는 얼마인가요?').",
    "real": "고객이 앱 채팅에 치듯 짧은 구어체. 줄임말이나 자기 상황을 "
            "섞고, 문서 문장을 그대로 베끼지 않는다"
            "(예: '예금 1년 넣으면 금리 몇 프로예요?').",
}
RULES = """\
- 기대 답(answer)은 주어진 사실(개정 충돌은 [지금 값]·[예전 값])만으로
  알 수 있는 내용을 한두 문장으로 쓴다. 사실의 값(숫자·단위)은 글자
  그대로 쓰고, 사실에 없는 숫자는 쓰지 않는다. 답 없음이면 '문서에
  없음'으로 시작한다.
- 질문에 정답 값을 넣지 않는다.
- JSON 하나만 출력한다: {"question": "...", "answer": "..."}"""


FIN_DOCS: dict = {}  # fact_day가 쓰는 문서 칸(load_fin_facts가 채움)


def fact_day(fact: dict) -> str:
    doc = FIN_DOCS.get(fact["doc_id"], {})
    return doc.get("effective") or doc.get("updated") or "-"


def fact_line(fact: dict, fin_docs: dict) -> str:
    day = fact_day(fact)
    doc = fin_docs[fact["doc_id"]]
    return (f"{fact['text']} (문서 {doc['title']}, 위치 {where(fact)}, "
            f"날짜 {day})")


def build_prompt(task: FinTask, docs: dict[str, Doc], facts: dict,
                 fin_docs: dict) -> str:
    lines = [f"[유형] {task.type}: {TYPES[task.type]}",
             f"[말투] {STYLES[task.style]}"]
    if task.type == "답 없음":
        lines.append(f"[{task.hint}]")
        for doc_id, text in task.passages:
            lines.append("[가까운 문서: 여기 답이 있는 질문은 안 된다]\n"
                         f"{docs[doc_id].title}\n{text.strip()}")
        lines.append("[문서 목록]")
        titles = dict.fromkeys(d.title for d in docs.values())
        lines += [f"- {t}" for t in titles]
    else:
        now = facts[task.keys[0]]
        name = "지금 값" if task.type == "개정 충돌" else "사실"
        lines.append(f"[{name}] {fact_line(now, fin_docs)}")
        if task.type == "개정 충돌":
            old = facts[task.keys[1]]
            lines.append(f"[예전 값] {fact_line(old, fin_docs)}")
        for doc_id, text in task.passages:
            lines.append(f"[문서 조각 doc_id={doc_id}] {docs[doc_id].title}"
                         f"\n{text.strip()}")
    lines.append(f"[규칙]\n{RULES}")
    return "\n".join(lines)


def prompt_hash() -> str:
    parts = [SYSTEM, RULES, json.dumps([TYPES, STYLES], ensure_ascii=False)]
    return sha256("\n".join(parts))


def synthesize(llm, tasks, docs, facts, fin_docs) -> list[Candidate]:
    """일마다 한 번 부른다(캐시가 있으면 키 없이 재생)."""
    out = []
    for task in tasks:
        prompt = build_prompt(task, docs, facts, fin_docs)
        out.append(parse(task, llm.generate(prompt, system=SYSTEM).text))
    return out


def parse(task: FinTask, text: str) -> Candidate:
    cand = Candidate(task)
    try:
        data = json.loads(text)
        cand.question = data["question"].strip()
        cand.answer = data["answer"].strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
    return cand


# ---- ③ 사실표 자동 검산

def check(cand: Candidate, docs: dict[str, Doc], facts: dict,
          no_answer: list[dict]) -> Checked:
    """통과하면 평가 항목을 만들고, 사람이 볼 까닭을 flags에 적는다."""
    task, out = cand.task, Checked(cand)
    if cand.problem:
        return out
    if task.type == "답 없음":
        return check_no_answer(out, docs, no_answer)
    now = facts[task.keys[0]]
    if not any(contains(cand.answer, v)
               for v in (now["value"], *now.get("also", []))):
        cand.problem, cand.detail = "③ 사실 값 없음", now["value"]
        return out
    known = set()
    for f in (facts[k] for k in task.keys):
        known |= numbers_with_unit(f["text"])
    for _, text in task.passages:
        known |= numbers_with_unit(text)
    answer = cand.answer
    for f in (facts[k] for k in task.keys):  # 사실 줄에 준 날짜
        known |= date_words(fact_day(f))
        answer = answer.replace(fact_day(f), "")  # '2026-07-01 기준'
    stray = numbers_with_unit(answer) - known
    if stray:
        cand.problem = "③ 숫자 불일치"
        cand.detail = "답에만 있는 숫자 " + ", ".join(sorted(stray))
        return out
    quotes = [text for _, text in task.passages]
    score = lexical_overlap(cand.question, quotes)
    if task.type not in NO_EASY and score >= EASY_OVERLAP:
        cand.problem, cand.detail = "③ 너무 쉬움", f"겹침 {score:.2f}"
        return out
    out.item = make_item(cand, docs, facts)
    out.flags = review_flags(cand, facts)
    return out


def check_no_answer(out: Checked, docs, no_answer) -> Checked:
    """주제가 사실표의 답 없음 주제면 낱말로 확인, 근처 주제는 사람이."""
    cand = out.cand
    if not cand.answer.startswith("문서에 없음"):
        cand.problem = "③ 답 없음 형식"
        return out
    topic = next((t for t in no_answer
                  if cand.task.hint == f"주제: {t['topic']}"), None)
    if topic is not None:
        words = topic["words"]
        if not any(w in cand.question for w in words):
            cand.problem = "③ 주제 낱말 없음"
            return out
        if any(w in d.text for d in docs.values() for w in words):
            cand.problem = "③ 문서에 주제 낱말이 있음"
            return out
    else:
        out.flags.append("답 없음(근처 주제): 정말 어느 문서에도 없는지")
    out.item = make_item(cand, docs, {})
    return out


def review_flags(cand: Candidate, facts: dict) -> list[str]:
    task, flags = cand.task, []
    now = facts[task.keys[0]]
    if task.type == "개정 충돌":
        old = facts[task.keys[1]]
        flags.append(f"옛 값 충돌: 지금 {now['value']} 대 옛 "
                     f"{old['value']}({old['doc_id']})")
    if now.get("hops"):
        flags.append("다중 홉: " + " → ".join(now["hops"]))
    return flags


def make_item(cand: Candidate, docs: dict[str, Doc],
              facts: dict) -> EvalItem:
    task = cand.task
    keys = list(task.keys)
    evidence = [value_evidence(facts[keys[0]], docs[facts[keys[0]]
                                                   ["doc_id"]])] \
        if keys else []
    now = facts[keys[0]] if keys else {}
    tags = {"type": task.type, "style": task.style, "source": "synth",
            "difficulty": "-", "table": bool(now.get("table")),
            "article": task.type == "조항 번호",
            "hops": bool(now.get("hops"))}
    return EvalItem(task.id, cand.question, cand.answer, evidence,
                    task.type != "답 없음", tags, keys[:1], keys[1:])


# ---- ④ 고르기

def select(checked: list[Checked], quota: dict = QUOTA):
    """유형마다 몫만큼(실제 말투를 먼저 60%), 한 문서 3개까지.
    나머지 앞 3개는 예비(검토에서 버리면 쓴다)."""
    per_doc: dict[str, int] = {}
    chosen, reserve = [], []
    for kind, count in quota.items():
        pool = [c for c in checked if c.item and c.item.tags["type"] == kind]
        picked: list[Checked] = []
        for style, limit in (("real", -(-count * 6 // 10)), (None, count)):
            for c in pool:
                doc = c.item.evidence[0].doc_id if c.item.evidence else ""
                if len(picked) >= limit:
                    break
                if c in picked or (style and c.item.tags["style"] != style):
                    continue
                if doc and per_doc.get(doc, 0) >= DOC_CAP:
                    continue
                picked.append(c)
                per_doc[doc] = per_doc.get(doc, 0) + 1
        chosen += picked
        reserve += [c for c in pool if c not in picked][:3]
    chosen.sort(key=lambda c: c.item.id)
    return chosen, reserve


# ---- 문서 묶음 해시(파서와 상관없이 원본 파일 바이트로)

def files_hash(folder: Path, facts_file: Path) -> str:
    """문서 파일과 사실표의 바이트. 머리말·메타데이터가 바뀌어도 바뀐다."""
    h = hashlib.sha256()
    for path in sorted(folder.iterdir()) + [facts_file]:
        h.update(path.name.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()
