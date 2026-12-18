"""내 문서로 평가 세트 초안 만들기(4장 장 끝 과제).

data/policy와 사실표(facts.toml) 대신 아무 문서 폴더(.md·.txt)로 만든다.
- 문서 id는 파일 이름(확장자 뺌), 제목은 머리말 title → 첫 '# ' 줄
  → 파일 이름 순으로 찾는다.
- 유형은 사실·절차·답 없음 셋. 비교는 주제 묶음이, 개정 충돌은
  사실표가 있어야 해서 뺀다.
- 사실표가 없으니 ④ 숫자 필터는 기대 답의 숫자를 인용 문장과만 맞춘다.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path

from ragkit.cache import CachedLLM
from ragkit.config import EMBED_MODEL, SYNTH_MODEL
from ragkit.cost import estimate_usd, load_prices
from ragkit.eval.synth import (
    REAL_SHARE, SEED, Task, passages, spread, synth_requests,
)
from ragkit.facts import FactTable
from ragkit.llm import Usage
from ragkit.pipeline import BATCH_SIZE, Doc

NO_FACTS = FactTable([], [])  # 빈 사실표: ④는 인용 문장만 대조
SUFFIXES = (".md", ".txt")
SHARES = {"사실": 0.5, "절차": 0.3, "답 없음": 0.2}  # 나머지는 사실로
MAX_N = 200  # 한 번에 만들 후보 수 상한(실수로 큰 비용을 쓰지 않게)
NEAR_CHARS = 3000  # 답 없음 프롬프트에 넣는 가까운 문서 길이
SYSTEM = (
    "당신은 아래 문서로 답하는 챗봇을 시험할 평가 질문을 만드는 "
    "사람입니다. 주어진 문서만 근거로 씁니다."
)
# 비용 미리 보기의 어림값(4장 합성 120회 실측에서)
TOKENS_PER_CHAR = 0.6  # 입력 토큰 / 프롬프트 글자 수(실측 0.58)
OUTPUT_TOKENS = 150  # 호출 한 번의 출력(생각 포함, 실측 평균 137)
QUESTION_TOKENS = 40  # 질문 하나 임베딩(실측 평균 38)


class DocsError(ValueError):
    """문서 폴더를 쓸 수 없을 때(문서 없음, 이름 겹침, 인코딩)."""


# ---- 문서 읽기

def read_folder(folder: Path) -> list[Doc]:
    """폴더 바로 아래의 .md·.txt를 읽는다(하위 폴더는 보지 않는다)."""
    paths = sorted(p for p in folder.iterdir()
                   if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not paths:
        raise DocsError(f"{folder}에 .md·.txt 파일이 없습니다.")
    docs, names = [], {}
    for path in paths:
        doc = read_one(path)
        if doc.id in names:
            raise DocsError(f"문서 id가 겹칩니다: {names[doc.id]}, "
                            f"{path.name}(파일 이름을 다르게 하세요)")
        names[doc.id] = path.name
        docs.append(doc)
    return docs


def read_one(path: Path) -> Doc:
    try:
        text = path.read_text("utf-8")
    except UnicodeDecodeError:
        raise DocsError(f"UTF-8로 읽지 못했습니다: {path}\n"
                        "  편집기에서 UTF-8로 다시 저장하세요.") from None
    meta, body = split_front_matter(text)
    title = meta.get("title") or first_heading(body) or path.stem
    return Doc(path.stem, title, body.strip())


def split_front_matter(text: str) -> tuple[dict, str]:
    """맨 위 --- 사이의 key: value를 떼어 낸다(없으면 빈 dict)."""
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        return {}, text
    head, body = text[4:].split("\n---\n", 1)
    meta = {}
    for line in head.splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body


def first_heading(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


# ---- ① 구간 뽑기

def own_plan(n: int) -> dict[str, int]:
    """후보 n개를 유형에 나눈다(n=20 → 사실 10, 절차 6, 답 없음 4)."""
    plan = {kind: math.floor(n * share) for kind, share in SHARES.items()}
    plan["사실"] += n - sum(plan.values())
    return plan


def sample_own_tasks(
    docs: dict[str, Doc], n: int, seed: int = SEED
) -> list[Task]:
    """synth.sample_tasks와 같은 방식(시드 0, 문서를 고르게)."""
    rng = random.Random(seed)
    parts = {doc_id: passages(doc) for doc_id, doc in docs.items()}
    usable = [doc_id for doc_id in docs if parts[doc_id]]
    if not usable:
        raise DocsError("질문을 만들 본문이 있는 문서가 없습니다.")
    used: set[tuple[str, int]] = set()

    def pick(doc_id: str) -> str:
        free = [i for i in range(len(parts[doc_id]))
                if (doc_id, i) not in used]
        i = rng.choice(free or range(len(parts[doc_id])))
        used.add((doc_id, i))
        return parts[doc_id][i]

    def style() -> str:
        return "real" if rng.random() < REAL_SHARE else "demo"

    plan, jobs = own_plan(n), []
    for kind in ("사실", "절차"):
        for doc_id in spread(rng, usable, plan[kind]):
            jobs.append((kind, style(), [(doc_id, pick(doc_id))], ""))
    for doc_id in spread(rng, usable, plan["답 없음"]):
        near = [(doc_id, docs[doc_id].text[:NEAR_CHARS])]
        hint = f"주제 근처: {docs[doc_id].title}"
        jobs.append(("답 없음", style(), near, hint))
    return [Task(f"c{i:03d}", *job) for i, job in enumerate(jobs, 1)]


# ---- 부르기 전 비용 미리 보기

@dataclass(frozen=True)
class Estimate:
    calls: int  # 새로 부를 합성 호출(캐시에 없는 것)
    cached: int  # 캐시에서 재생할 합성 호출
    input_tokens: int
    output_tokens: int
    embed_calls: int  # 중복 필터 임베딩(최대)
    embed_tokens: int
    usd: float


def estimate(
    llm: CachedLLM, tasks: list[Task], docs: dict[str, Doc]
) -> Estimate:
    """프롬프트 글자 수로 토큰을 어림한다. 단가는 prices.toml."""
    new = [prompt for _, prompt, attempt in synth_requests(tasks, docs)
           if not llm.knows(prompt, system=SYSTEM, attempt=attempt)]
    chars = sum(len(SYSTEM) + len(prompt) for prompt in new)
    input_tokens = math.ceil(chars * TOKENS_PER_CHAR)
    output_tokens = OUTPUT_TOKENS * len(new)
    embed_calls = math.ceil(len(tasks) / BATCH_SIZE) if new else 0
    embed_tokens = QUESTION_TOKENS * len(tasks) if new else 0
    prices = load_prices()
    usd = estimate_usd(SYNTH_MODEL, Usage(input_tokens, output_tokens),
                       prices)
    usd += estimate_usd(EMBED_MODEL, Usage(embed_tokens), prices)
    return Estimate(len(new), len(tasks) - len(new), input_tokens,
                    output_tokens, embed_calls, embed_tokens, usd)
