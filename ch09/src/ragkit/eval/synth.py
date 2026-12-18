"""평가 세트 후보 합성(4장 절차 ①~③): 구간 뽑기 → LLM → 인용 위치.

- 구간은 시드 0으로 뽑는다(같은 시드면 같은 후보 목록).
- LLM(합성 모델)은 질문·기대 답·근거 인용을 JSON으로 낸다.
- 인용의 위치(start·end)는 LLM이 아니라 코드가 원문에서 찾는다.
"""

import json
import random
from collections import Counter
from dataclasses import dataclass, field

from ragkit.cache import CachedLLM
from ragkit.eval.evalset import Evidence, make_evidence, sha256
from ragkit.facts import FactTable
from ragkit.pipeline import Doc

SEED = 0
PASSAGE_CHARS = 400  # 구간 하나의 최대 길이
REAL_SHARE = 0.6  # 후보 가운데 실제 말투 비율
# 유형마다 만들 후보 수(약 2.4배를 만들어 필터·검토에서 버린다)
PLAN = {"사실": 34, "절차": 24, "비교": 24, "개정 충돌": 16, "답 없음": 22}
# 비교 질문은 주제가 가까운 두 문서에서
TOPICS = [
    ["reg-01", "reg-14", "reg-15", "faq-01"],
    ["reg-02", "reg-03", "faq-04"],
    ["reg-04", "reg-05", "faq-02", "reg-17"],
    ["reg-06", "reg-07", "faq-06", "reg-13"],
    ["reg-08", "reg-09", "reg-11", "reg-12", "faq-03", "faq-05"],
    ["onb-01", "onb-02", "onb-03", "onb-08", "reg-18", "reg-10"],
    ["onb-04", "onb-05", "onb-06", "onb-07", "reg-16"],
]
# 머리 줄(제목·문서 번호·시행일 등)은 구간에서 뺀다
SKIP_LINES = ("# ", "- 문서 번호", "- 시행일", "- 담당", "- 마지막 수정",
              "- 공지일", "마지막 수정", "위키 홈", "사내 위키에서")


@dataclass(frozen=True)
class Task:
    """LLM에게 줄 일 하나: 유형·말투와 근거로 쓸 글."""

    id: str
    type: str
    style: str  # demo 또는 real
    passages: list[tuple[str, str]]  # (doc_id, 글)
    hint: str = ""


@dataclass
class Candidate:
    task: Task
    question: str = ""
    answer: str = ""
    quotes: list[tuple[str, str]] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    problem: str | None = None  # 필터에서 걸린 이유(없으면 통과)
    detail: str = ""  # 걸린 까닭의 숫자(겹침 비율, 가까운 질문 등)


# ---- ① 구간 뽑기

def passages(doc: Doc) -> list[str]:
    """문서를 줄 단위로 묶어 400자 이하 구간들로."""
    lines = [line for line in doc.text.splitlines()
             if line.strip() and not line.startswith(SKIP_LINES)]
    groups, current = [], ""
    for line in lines:
        if current and len(current) + len(line) > PASSAGE_CHARS:
            groups.append(current)
            current = ""
        current += line + "\n"
    if groups and len(current) < PASSAGE_CHARS // 2:
        groups[-1] += current  # 짧은 꼬리는 앞 구간에 붙인다
    elif current:
        groups.append(current)
    return groups


def sample_tasks(
    docs: dict[str, Doc], table: FactTable, seed: int = SEED
) -> list[Task]:
    """유형마다 PLAN 수만큼. 문서는 고르게(한 문서에 몰리지 않게)."""
    rng = random.Random(seed)
    used: set[tuple[str, int]] = set()  # 이미 쓴 (문서, 구간 번호)

    def pick(doc_id: str) -> str:
        parts = passages(docs[doc_id])
        free = [n for n in range(len(parts)) if (doc_id, n) not in used]
        n = rng.choice(free or range(len(parts)))
        used.add((doc_id, n))
        return parts[n]

    def style() -> str:
        return "real" if rng.random() < REAL_SHARE else "demo"

    jobs = []
    plain = [d for d in docs if not d.startswith("ntc-")]
    for doc_id in spread(rng, list(docs), PLAN["사실"]):
        jobs.append(("사실", style(), [(doc_id, pick(doc_id))], ""))
    for doc_id in spread(rng, plain, PLAN["절차"]):
        jobs.append(("절차", style(), [(doc_id, pick(doc_id))], ""))
    for _ in range(PLAN["비교"]):
        a, b = rng.sample(rng.choice(TOPICS), 2)
        both = [(a, docs[a].text), (b, docs[b].text)]
        jobs.append(("비교", style(), both, ""))
    for notice, old in conflict_pairs(table, rng, PLAN["개정 충돌"]):
        both = [(notice.doc_id, docs[notice.doc_id].text),
                (old.doc_id, docs[old.doc_id].text)]
        jobs.append(("개정 충돌", style(), both, notice.text))
    for hint, near in no_answer_hints(rng, docs, table, PLAN["답 없음"]):
        jobs.append(("답 없음", style(), near, hint))
    return [Task(f"c{n:03d}", *job) for n, job in enumerate(jobs, 1)]


def spread(rng: random.Random, ids: list[str], count: int) -> list[str]:
    """문서를 섞어 한 바퀴씩 돈다(count가 문서 수보다 크면 두 바퀴)."""
    order = []
    while len(order) < count:
        batch = ids[:]
        rng.shuffle(batch)
        order += batch
    return order[:count]


# 공지마다 바뀌기 전 값이 적힌 사실 키의 뒷부분
OLD_FOR = {"ntc1": "carryover_old", "ntc2": "days_old",
           "ntc3": "per_diem_old", "ntc4": "timing_old"}


def conflict_pairs(table: FactTable, rng: random.Random, count: int):
    """(새 공지 사실, 옛 규정 사실) 짝. 옛 값 키는 '_old'로 끝난다."""
    notices = [f for d in table.docs if d.kind == "개정 공지"
               for f in d.facts]
    olds = [f for d in table.docs for f in d.facts
            if f.key.endswith("_old")]
    pairs = []
    for notice in notices:
        topic = notice.key.split(".")[0]  # ntc1 → 같은 공지의 사실들
        doc_olds = [o for o in olds if OLD_FOR[topic] in o.key]
        for old in doc_olds:
            pairs.append((notice, old))
    rng.shuffle(pairs)
    return (pairs * 2)[:count]



def no_answer_hints(rng, docs: dict[str, Doc], table: FactTable, count):
    """답 없음 주제: 2장에서 정한 3개 + 문서 주제 '근처'(그 문서도 줌)."""
    fixed = [(f"주제: {t['topic']}", []) for t in table.no_answer]
    near = [(f"주제 근처: {docs[d].title}", [(d, docs[d].text)])
            for d in spread(rng, list(docs), count - len(fixed))]
    return fixed + near


# ---- ② LLM에게 줄 글

SYSTEM = (
    "당신은 가상 회사 윤슬웍스의 사내 규정 챗봇을 시험할 평가 질문을 "
    "만드는 사람입니다. 주어진 문서만 근거로 씁니다."
)
TYPES = {
    "사실": "한 문서에 적힌 사실 하나(숫자·기간·대상·이름)를 묻는다.",
    "절차": "무엇을, 어디서, 어떤 순서로 하는지(신청·처리 방법)를 묻는다.",
    "비교": "두 문서를 모두 읽어야 답할 수 있는 질문(두 규정의 차이나 "
            "함께 따져야 할 조건). 인용은 두 문서에서 하나씩.",
    "개정 충돌": "새 공지가 옛 규정의 값을 바꾼 내용을 묻는다. 기대 답은 "
                "새 공지 기준이고 옛 값이 바뀌었다고 밝힌다. 인용은 새 "
                "공지와 옛 문서에서 하나씩.",
    "답 없음": "직원이 물을 법하지만 아래 문서 목록 어디에도 답이 없는 "
              "질문. 문서에 있는 내용의 숫자만 바꾼 질문은 안 된다.",
}
STYLES = {
    "demo": "문서에 나오는 용어로 또박또박 쓴 질문"
            "(예: '본인 결혼 시 경조 휴가는 며칠인가요?').",
    "real": "직원이 사내 메신저에 치듯 짧은 구어체. 줄임말이나 자기 "
            "상황을 섞고, 문서 문장을 그대로 베끼지 않는다"
            "(예: '맥북 고장났는데 어디다 말해요?').",
}
RULES = """\
- 인용(quote)은 [문서]의 글을 한 글자도 바꾸지 않고 복사한 연속된 한두 문장.
  요약하거나 '…'로 줄이지 않는다.
- 기대 답(answer)은 인용만으로 알 수 있는 내용을 한두 문장으로. 인용에 없는
  숫자를 쓰지 않는다. 답 없음이면 '문서에 없음'으로 시작한다.
- 질문에 정답을 넣지 않는다.
- JSON 하나만 출력한다:
  {"question": "...", "answer": "...",
   "quotes": [{"doc_id": "...", "quote": "..."}]}
  답 없음이면 quotes는 빈 목록이다."""


def build_prompt(task: Task, docs: dict[str, Doc]) -> str:
    lines = [f"[유형] {task.type}: {TYPES[task.type]}",
             f"[말투] {STYLES[task.style]}"]
    if task.type == "답 없음":
        lines.append(f"[{task.hint}]")
        for doc_id, text in task.passages:
            lines.append("[가까운 문서: 여기 답이 있는 질문은 안 된다]\n"
                         f"{docs[doc_id].title}\n{text.strip()}")
        lines.append("[문서 목록]")
        lines += [f"- {d.title}" for d in docs.values()]
    else:
        if task.hint:
            lines.append(f"[공지의 이 내용에서 출발] {task.hint}")
        for doc_id, text in task.passages:
            title = docs[doc_id].title
            lines.append(f"[문서 doc_id={doc_id}] {title}\n{text.strip()}")
    lines.append(f"[규칙]\n{RULES}")
    return "\n".join(lines)


def prompt_hash() -> str:
    """프롬프트 틀이 바뀌면 다른 평가 세트다(머리 정보에 남김)."""
    parts = [SYSTEM, RULES, json.dumps([TYPES, STYLES], ensure_ascii=False)]
    return sha256("\n".join(parts))


# ---- ③ 답 읽기와 인용 위치

def synth_requests(tasks: list[Task], docs: dict[str, Doc]):
    """일마다 (일, 프롬프트, 몇 번째). 비용 미리 보기도 이것을 쓴다."""
    seen = Counter()
    for task in tasks:
        prompt = build_prompt(task, docs)
        # 같은 글을 또 보내면 캐시가 같은 답을 주므로 몇 번째인지 붙인다
        yield task, prompt, seen[prompt]
        seen[prompt] += 1


def synthesize(
    llm: CachedLLM, tasks: list[Task], docs: dict[str, Doc],
    system: str = SYSTEM,
) -> list[Candidate]:
    """일마다 한 번 부른다(캐시가 있으면 키 없이 재생)."""
    candidates = []
    for task, prompt, attempt in synth_requests(tasks, docs):
        result = llm.generate(prompt, system=system, attempt=attempt)
        candidates.append(parse(task, result.text, docs))
    return candidates


def parse(task: Task, text: str, docs: dict[str, Doc]) -> Candidate:
    """JSON을 읽고 인용마다 원문 위치를 찾는다. 못 찾으면 problem."""
    cand = Candidate(task)
    try:
        data = json.loads(text)
        cand.question = data["question"].strip()
        cand.answer = data["answer"].strip()
        cand.quotes = [(q["doc_id"], q["quote"]) for q in data["quotes"]]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
        return cand
    if task.type == "답 없음":
        if cand.quotes:
            cand.problem = "형식 오류"  # 답 없음인데 인용을 댔다
        return cand
    allowed = {doc_id for doc_id, _ in task.passages}
    for doc_id, quote in cand.quotes:
        found = None
        if doc_id in allowed:
            found = make_evidence(docs[doc_id], quote)
        if found is None:
            cand.problem = "① 인용이 원문에 없음"
            return cand
        cand.evidence.append(found)
    if not cand.evidence:
        cand.problem = "① 인용 없음"
    elif len({e.doc_id for e in cand.evidence}) < NEED_DOCS[task.type]:
        cand.problem = "① 근거 문서 부족"  # 두 문서가 필요한데 하나뿐
    return cand


NEED_DOCS = {"사실": 1, "절차": 1, "비교": 2, "개정 충돌": 2, "답 없음": 0}
