"""4부 평가 세트 law-v1 합성(14장): 4장 절차 ①~⑤를 법령 조문으로.

그래프와 따로 만든다(day11 결정 3). 근거 조문 짝을 고를 때 참조 그래프
(정규식)를 쓰지 않는다. LLM이 시작 조문 본문과 세 법령 전체 목차를 읽고
스스로 짝을 고른다. 그래프가 정답 경로를 미리 알지 못하게 하려는 것이다.

① 시작 조문 뽑기(시드 0, 법령 단계별 몫)
② LLM(합성 모델 gemini-3.8-flash)
   다중 홉: 1) 목차에서 함께 읽어야 할 조문 1~2개 고르기
            2) 시작 조문 + 고른 조문 본문으로 질문·기대 답·조문별 인용
   단일 홉: 조문 하나로 답이 끝나는 질문
   답 없음: 세 법령 어디에도 답이 없는 질문(목차를 보고)
③ 인용 위치는 코드가 원문에서 찾는다(4장 make_evidence)
④ 기계 거르기(탈락): 형식 오류·합성 거절·없는 조문 id·인용이 원문에
   없음·다중 홉인데 근거 조문 1개·너무 쉬움·숫자 불일치·중복
⑤ 고르기와 검토 시트. 탈락까지는 아니지만 사람이 꼭 볼 것은 점검
   열로 표시한다(조문 번호 지름길, 법령 단계 언급, 한 조문 숫자)
"""

import json
import random
import re
from dataclasses import dataclass, field

from ragkit.eval.evalset import EvalItem, Evidence, make_evidence, sha256
from ragkit.eval.filters import EASY_OVERLAP, difficulty, lexical_overlap
from ragkit.facts import numbers_with_unit
from ragkit.law import level_of, table_of_contents
from ragkit.parse import Doc

SEED = 0
REAL_SHARE = 0.6  # 실제 말투 비율(4장과 같음)
MULTI, SINGLE, NONE = "다중 홉", "단일 홉", "답 없음"
DELEGATION = "위임"  # 근거 조문이 법령 단계(법·영·규칙) 둘 이상에 걸침
# 후보 수: 시작 조문을 법령 단계별로 뽑는다(약 2배를 만들어 버린다)
PLAN = {
    MULTI: {"법": 40, "영": 22, "규칙": 8},
    SINGLE: {"법": 35, "영": 22, "규칙": 8},
    NONE: {"법": 20},
}
# 고를 문항 수: 60문항, 다중 홉 절반, 답 없음 15%
QUOTA = {MULTI: 30, SINGLE: 21, NONE: 9}
RESERVE = {MULTI: 10, SINGLE: 6, NONE: 4}  # 버림 대비 예비(시트에 함께)
EVIDENCE_CAP = 3  # 한 조문이 근거로 들어가는 문항은 3개까지
MIN_CHARS = 120  # 이보다 짧은 조문은 시작 조문으로 뽑지 않는다
SKIP_HEADINGS = ("목적", "서식")  # 질문거리가 없는 조문
# 질문에 조문 번호가 있으면 검색 지름길: '제60조', '60조', '법 제60조'
ARTICLE_IN_TEXT = re.compile(r"(?:제\s*)?\d+\s*조(?:의\s*\d+)?")
LEVEL_WORDS = re.compile(r"시행령|시행규칙|대통령령|고용노동부령")


@dataclass(frozen=True)
class Task:
    id: str
    type: str  # 다중 홉 · 단일 홉 · 답 없음
    style: str  # demo · real
    seed: str  # 시작 조문 id


@dataclass
class Candidate:
    task: Task
    partners: list[str] = field(default_factory=list)  # 고른 조문
    why: str = ""  # 그 조문을 고른 까닭(LLM)
    question: str = ""
    answer: str = ""
    evidence: list[Evidence] = field(default_factory=list)
    problem: str | None = None
    detail: str = ""
    # 2차만: 조문마다 '이 조문만으로 아는 것 / 없으면 빠지는 것'
    parts: list[dict] = field(default_factory=list)

    def articles(self) -> list[str]:
        """근거 조문 id(나온 차례, 중복 없음)."""
        return list(dict.fromkeys(e.doc_id for e in self.evidence))


# ---- ① 시작 조문 뽑기

def usable(doc: Doc) -> bool:
    heading = doc.meta.get("heading", "")
    return len(doc.text) >= MIN_CHARS and heading not in SKIP_HEADINGS


def sample_tasks(docs: list[Doc], seed: int = SEED) -> list[Task]:
    """유형·법령 단계마다 몫만큼. 한 유형 안에서는 조문이 겹치지 않게."""
    rng = random.Random(seed)
    jobs = []
    for kind, shares in PLAN.items():
        for level, count in shares.items():
            pool = [d.id for d in docs
                    if level_of(d.id) == level and usable(d)]
            rng.shuffle(pool)
            jobs += [(kind, doc_id) for doc_id in cycle(pool, count)]
    return [Task(f"l{n:03d}", kind, style(rng), doc_id)
            for n, (kind, doc_id) in enumerate(jobs, 1)]


def cycle(pool: list, count: int) -> list:
    """앞에서부터 count개. 모자라면 처음부터 다시 돈다."""
    return [pool[i % len(pool)] for i in range(count)]


def style(rng: random.Random) -> str:
    return "real" if rng.random() < REAL_SHARE else "demo"


# ---- ② LLM에게 줄 글

SYSTEM = (
    "당신은 근로기준법·시행령·시행규칙으로 답하는 법령 챗봇을 시험할 평가 "
    "질문을 만드는 사람입니다. 주어진 조문과 목차만 근거로 씁니다."
)
PICK = """\
[할 일] 아래 시작 조문만 읽어서는 답이 완성되지 않고, 다른 조문 한두 개를
함께 읽어야 답이 나오는 질문을 만들려고 합니다. 함께 읽어야 할 조문을
[목차]에서 1~2개 고르세요. 같은 법의 다른 조여도 되고, 법·시행령·시행규칙
사이를 오가도 됩니다. 시작 조문 자신은 고르지 않습니다.
JSON 하나만 출력합니다: {"partners": ["목차의 id"], "why": "한 문장"}"""
TYPES = {
    MULTI: "질문의 답에 [조문]들의 내용이 모두 필요해야 한다. 한 조문만 "
           "읽어서는 답이 완성되지 않는다. 인용은 조문마다 적어도 하나.",
    SINGLE: "질문의 답이 이 조문 하나로 끝나야 한다. 조문 안에서 다른 "
            "조문('제N조에 따른')이나 하위 법령('대통령령으로 정하는')에 "
            "넘긴 부분은 묻지 않는다.",
    NONE: "직장인이 근로 문제로 물을 법하지만 [목차]의 어느 조문에도 답이 "
          "없을 질문(다른 법·회사 사정·금액 시세 등). 조문에 있는 내용의 "
          "숫자만 바꾼 질문은 안 된다.",
}
STYLES = {
    "demo": "법령 용어로 또박또박 쓴 질문"
            "(예: '연차 유급휴가는 몇 일까지 가산되나요?').",
    "real": "직원이 사내 메신저에 치듯 짧은 구어체. 자기 상황을 섞고 조문 "
            "문장을 그대로 베끼지 않는다(예: '입사 3년 차인데 연차 더 "
            "붙나요?').",
}
RULES = """\
- 질문에 조문 번호(제N조·법 제N조 등)를 넣지 않는다.
- 인용(quote)은 [조문] 본문을 한 글자도 바꾸지 않고 복사한 연속된 한두
  문장. 요약하거나 '…'로 줄이지 않는다. article에는 그 조문의 id를 쓴다.
- 기대 답(answer)은 인용만으로 알 수 있는 내용을 한두 문장으로. 인용에
  없는 숫자를 쓰지 않는다. 답 없음이면 '법령에 없음'으로 시작한다.
- 질문에 정답을 넣지 않는다.
- 이 조문들로 자연스러운 질문을 만들 수 없으면 {"skip": "까닭"}만 낸다.
- JSON 하나만 출력한다:
  {"question": "...", "answer": "...",
   "quotes": [{"article": "법:60", "quote": "..."}]}
  답 없음이면 quotes는 빈 목록이다."""


def article_block(doc: Doc) -> str:
    return f"[조문] {doc.id} {doc.title}\n{doc.text}"


def pick_prompt(task: Task, docs: dict[str, Doc], toc: str) -> str:
    seed = docs[task.seed]
    return (f"[시작 조문] {seed.id} {seed.title}\n{seed.text}\n"
            f"[목차: 근로기준법·시행령·시행규칙 전체 조문]\n{toc}\n{PICK}")


def write_prompt(task: Task, ids: list[str], docs: dict[str, Doc],
                 toc: str) -> str:
    lines = [f"[유형] {task.type}: {TYPES[task.type]}",
             f"[말투] {STYLES[task.style]}"]
    if task.type == NONE:
        lines.append("[가까운 조문: 여기 답이 있는 질문은 안 된다]\n"
                     + article_block(docs[task.seed]))
        lines.append(f"[목차: 이 목차의 어느 조문에도 답이 없어야 한다]"
                     f"\n{toc}")
    else:
        lines += [article_block(docs[i]) for i in ids]
    lines.append(f"[규칙]\n{RULES}")
    return "\n".join(lines)


def prompt_hash() -> str:
    parts = [SYSTEM, PICK, RULES,
             json.dumps([TYPES, STYLES], ensure_ascii=False)]
    return sha256("\n".join(parts))


# ---- ②·③ 합성과 인용 위치

def synthesize(llm, tasks: list[Task], docs: dict[str, Doc]
               ) -> list[Candidate]:
    toc = table_of_contents(list(docs.values()))
    cands = []
    for task in tasks:
        cand = Candidate(task)
        ids = [task.seed]
        if task.type == MULTI:
            text = llm.generate(pick_prompt(task, docs, toc),
                                system=SYSTEM).text
            read_partners(cand, text, docs)
            ids += cand.partners
        if not cand.problem:
            text = llm.generate(write_prompt(task, ids, docs, toc),
                                system=SYSTEM).text
            read_question(cand, text, docs, ids)
        cands.append(cand)
    return cands


def read_partners(cand: Candidate, text: str, docs: dict) -> None:
    try:
        data = json.loads(text)
        picked = [str(p).strip() for p in data["partners"]]
        cand.why = str(data.get("why", "")).strip()
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
        return
    unknown = [p for p in picked if p not in docs]
    picked = [p for p in dict.fromkeys(picked)
              if p in docs and p != cand.task.seed][:2]
    cand.partners = picked
    if unknown or not picked:
        cand.problem = "① 고른 조문 id 없음"
        cand.detail = ", ".join(unknown) or "고른 조문 없음"


def read_question(cand: Candidate, text: str, docs: dict,
                  allowed: list[str]) -> None:
    try:
        data = json.loads(text)
        if "skip" in data:
            cand.problem, cand.detail = "② 합성 거절", str(data["skip"])
            return
        cand.question = data["question"].strip()
        cand.answer = data["answer"].strip()
        quotes = [(str(q["article"]).strip(), str(q["quote"]))
                  for q in data["quotes"]]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
        return
    if cand.task.type == NONE:
        if quotes:
            cand.problem = "형식 오류"
        return
    for article, quote in quotes:
        if article not in allowed:
            cand.problem, cand.detail = "③ 근거 조문 id 없음", article
            return
        found = make_evidence(docs[article], quote)
        if found is None:
            cand.problem, cand.detail = "③ 인용이 원문에 없음", article
            return
        cand.evidence.append(found)
    if not cand.evidence:
        cand.problem = "③ 인용 없음"


# ---- ④ 기계 거르기

def stray_numbers(cand: Candidate) -> set[str]:
    """기대 답에만 있고 인용에는 없는 숫자(조·항·호 번호는 뺀다)."""
    known = set()
    for e in cand.evidence:
        known |= numbers_with_unit(e.quote)
    return numbers_with_unit(cand.answer) - known


def rule_check(cand: Candidate) -> None:
    """다중 홉 근거 수 → 너무 쉬움 → 숫자 불일치(앞에서 걸리면 멈춤)."""
    if cand.problem or not cand.evidence:
        return
    if cand.task.type == MULTI and len(cand.articles()) < 2:
        cand.problem = "④ 다중 홉인데 근거 조문 1개"
        return
    score = lexical_overlap(cand.question, [e.quote for e in cand.evidence])
    if score >= EASY_OVERLAP:
        cand.problem, cand.detail = "④ 너무 쉬움", f"겹침 {score:.2f}"
    elif stray_numbers(cand):
        cand.problem = "④ 숫자 불일치"
        cand.detail = "답에만 있는 숫자 " + ", ".join(
            sorted(stray_numbers(cand)))


# ---- ⑤ 사람이 볼 점검 열

def article_shortcut(question: str) -> str:
    """질문에 든 조문 번호(검색 지름길). 없으면 ''."""
    return ", ".join(m.group(0) for m in ARTICLE_IN_TEXT.finditer(question))


def level_words(question: str) -> str:
    return ", ".join(dict.fromkeys(LEVEL_WORDS.findall(question)))


def one_article_numbers(item: EvalItem) -> str:
    """다중 홉인데 기대 답의 숫자가 모두 한 조문 인용에서 나왔으면 그
    조문 id(다른 조문 없이도 풀릴 수 있다는 신호). 아니면 ''."""
    if item.tags["type"] != MULTI:
        return ""
    wanted = numbers_with_unit(item.answer)
    if not wanted:
        return ""
    for article in item.tags["articles"]:
        quotes = " ".join(e.quote for e in item.evidence
                          if e.doc_id == article)
        if wanted <= numbers_with_unit(quotes):
            return article
    return ""


def checks(item: EvalItem, docs: dict[str, Doc]) -> dict[str, str]:
    """검토 시트 점검 열. 값이 '' 또는 '예'면 문제없음."""
    articles = item.tags.get("articles", [])
    missing = [a for a in articles if a not in docs]
    return {
        "근거 id 존재": "예" if not missing else "없음: " + ", ".join(
            missing),
        "근거 조문 수": str(len(articles)),
        "조문 번호 지름길": article_shortcut(item.question),
        "법령 단계 언급": level_words(item.question),
        "한 조문 숫자": one_article_numbers(item),
    }


def soft_flags(item: EvalItem, docs: dict[str, Doc]) -> list[str]:
    """탈락까지는 아니지만 사람이 꼭 볼 까닭(고르기에서 뒤로 민다)."""
    c = checks(item, docs)
    flags = []
    if c["근거 id 존재"] != "예":
        flags.append("근거 id 없음")
    if c["조문 번호 지름길"]:
        flags.append("조문 번호 지름길")
    if c["한 조문 숫자"]:
        flags.append("한 조문으로 풀릴 수도")
    return flags


def to_item(cand: Candidate) -> EvalItem:
    t = cand.task
    articles = cand.articles()
    levels = {level_of(a) for a in articles}
    tags = {"type": t.type, "style": t.style, "source": "synth",
            "difficulty": difficulty(cand), "seed": t.seed,
            "articles": articles, "delegation": len(levels) > 1}
    if cand.parts:  # 2차 추가 묶음만
        tags["parts"] = cand.parts
    return EvalItem(t.id, cand.question, cand.answer, cand.evidence,
                    t.type != NONE, tags)


def tag_text(item: EvalItem) -> str:
    """시트에 보일 태그: '다중 홉 · 위임'처럼."""
    tags = [item.tags["type"]]
    if item.tags.get("delegation"):
        tags.append(DELEGATION)
    return " · ".join(tags)


def select(items: list[EvalItem], docs: dict[str, Doc]
           ) -> tuple[list[EvalItem], list[EvalItem]]:
    """유형마다 QUOTA만큼, 점검에 걸리지 않은 것 먼저, 실제 말투 60%,
    한 조문은 근거로 3번까지. 남은 앞 RESERVE개는 예비."""
    used: dict[str, int] = {}
    chosen, reserve = [], []
    for kind, count in QUOTA.items():
        pool = [i for i in items if i.tags["type"] == kind]
        pool.sort(key=lambda i: bool(soft_flags(i, docs)))  # 안정 정렬
        picked = take(pool, count, used)
        chosen += picked
        rest = [i for i in pool if i not in picked]
        reserve += take(rest, RESERVE[kind], dict(used))
    return chosen, reserve


def take(pool: list[EvalItem], count: int, used: dict) -> list:
    picked = []
    for want_real in (True, False):
        limit = round(count * REAL_SHARE) if want_real else count
        for item in pool:
            if len(picked) >= limit:
                break
            if item in picked or (want_real and
                                  item.tags["style"] != "real"):
                continue
            keys = item.tags["articles"] or [item.tags["seed"]]
            if any(used.get(a, 0) >= EVIDENCE_CAP for a in keys):
                continue
            picked.append(item)
            for a in keys:
                used[a] = used.get(a, 0) + 1
    return picked


# ---- 2차 다중 홉(추가 묶음): 1차 검토 뒤
# 1차 검토에서 다중 홉 40개(본 30 + 예비 10) 중 25개가 한 조문으로
# 풀려 단일 홉으로 바뀌었다. 까닭은 (가) 위임받은 시행령·규칙 조문이 법
# 문구를 그대로 받아 혼자 답이 됨 (나) 한 조문씩 풀리는 두 질문을 이어
# 붙인 꼴. 2차는 답의 핵심 요소가 두 조문에 나뉘어 있어야 한다는 것을
# 모델이 조문마다 적게 하고, 그 설명이 없으면 거른다. 짝은 여전히 LLM이
# 목차를 보고 고른다(정규식 그래프를 쓰지 않음).

EXTRA_TASKS = 60  # 2차 후보 수(약 25개 통과가 목표)
EXTRA_KEEP = 30  # 추가 묶음으로 시트에 올리는 최대 수
PICK_HINT = """\
[주의] 하위 법령 조문이 상위 법 문구를 그대로 받아 혼자서 답이 되는 짝,
또는 조문마다 따로 풀리는 두 물음이 되는 짝은 고르지 않습니다. 시작 조문이
'대통령령으로 정하는'·'제N조에 따른'처럼 다른 조문에 내용을 맡긴 부분이
있으면, 그 내용을 정한 조문을 고르는 것이 좋습니다."""
SPLIT = (
    "하나의 물음에 답하려면 두 조문을 합쳐야 한다. 기대 답의 핵심 요소"
    "(수치·조건·주체·기한)가 두 조문에 나뉘어 있어서, 어느 한 조문만 주면 "
    "답이 불완전해야 한다. 다음은 안 된다: (가) 하위 법령 조문이 상위 법 "
    "문구를 그대로 받아 혼자서 답이 되는 경우 (나) 조문마다 따로 풀리는 두 "
    "물음을 '그리고'·'또'로 이어 붙인 질문. 좋은 예: 법 조문이 '대통령령으로 "
    "정하는 기간 안에' 하라고 하고 시행령 조문이 그 기간을 정할 때 '누가 "
    "얼마 안에 해야 하나요?'"
)
PARTS_RULE = """\
- 위 JSON에 "parts"를 더한다. 인용한 조문마다 한 줄씩:
  "parts": [{"article": "법:60", "alone": "이 조문만으로 알 수 있는 것",
             "missing": "이 조문이 없으면 답에서 빠지는 것"}]
  missing이 비는 조문이 있으면 그 조문은 답에 필요 없다는 뜻이니 그런
  질문은 만들지 않는다."""


def extra_tasks(docs: list[Doc], first: list[Task],
                seed: int = SEED) -> list[Task]:
    """1차에서 시작 조문으로 쓰지 않은 조문 먼저, 모자라면 1차에서 다중
    홉 시작 조문이 아니었던 조문. id는 a001부터."""
    rng = random.Random(seed)
    any_seed = {t.seed for t in first}
    multi_seed = {t.seed for t in first if t.type == MULTI}
    fresh = [d.id for d in docs if usable(d) and d.id not in any_seed]
    second = [d.id for d in docs if usable(d) and d.id in any_seed
              and d.id not in multi_seed]
    rng.shuffle(fresh)
    rng.shuffle(second)
    seeds = (fresh + second)[:EXTRA_TASKS]
    return [Task(f"a{n:03d}", MULTI, style(rng), s)
            for n, s in enumerate(seeds, 1)]


def split_prompt(task: Task, ids: list[str], docs: dict[str, Doc]) -> str:
    lines = [f"[유형] 다중 홉: {SPLIT}", f"[말투] {STYLES[task.style]}"]
    lines += [article_block(docs[i]) for i in ids]
    lines.append(f"[규칙]\n{RULES}\n{PARTS_RULE}")
    return "\n".join(lines)


def split_prompt_hash() -> str:
    return sha256("\n".join([SYSTEM, PICK, PICK_HINT, SPLIT, RULES,
                             PARTS_RULE]))


def synthesize_split(llm, tasks: list[Task], docs: dict[str, Doc]
                     ) -> list[Candidate]:
    toc = table_of_contents(list(docs.values()))
    cands = []
    for task in tasks:
        cand = Candidate(task)
        prompt = pick_prompt(task, docs, toc) + "\n" + PICK_HINT
        read_partners(cand, llm.generate(prompt, system=SYSTEM).text, docs)
        if not cand.problem:
            ids = [task.seed] + cand.partners
            text = llm.generate(split_prompt(task, ids, docs),
                                system=SYSTEM).text
            read_question(cand, text, docs, ids)
            read_parts(cand, text)
        cands.append(cand)
    return cands


def read_parts(cand: Candidate, text: str) -> None:
    """인용한 조문마다 '없으면 빠지는 것'이 적혀 있어야 한다."""
    if cand.problem:
        return
    try:
        rows = [{"article": str(p["article"]).strip(),
                 "alone": str(p.get("alone", "")).strip(),
                 "missing": str(p.get("missing", "")).strip()}
                for p in json.loads(text)["parts"]]
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        cand.problem = "형식 오류"
        return
    told = {r["article"] for r in rows if r["missing"]}
    left = [a for a in cand.articles() if a not in told]
    if left:
        cand.problem, cand.detail = "④ 나뉨 설명 없음", ", ".join(left)
        return
    cand.parts = rows


def parts_text(item: EvalItem) -> str:
    """시트에 보일 나뉨 설명: '법:60 없으면: …'을 한 줄에 하나."""
    return "\n".join(f"{p['article']} 없으면: {p['missing']}"
                     for p in item.tags.get("parts", []))


def select_extra(items: list[EvalItem], docs: dict[str, Doc]
                 ) -> list[EvalItem]:
    """점검에 걸리지 않은 것 먼저, 실제 말투 60%, 한 조문은 근거로
    3번까지, EXTRA_KEEP개까지."""
    pool = sorted(items, key=lambda i: bool(soft_flags(i, docs)))
    return take(pool, EXTRA_KEEP, {})
