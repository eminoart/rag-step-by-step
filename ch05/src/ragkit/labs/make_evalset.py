"""평가 세트 초안을 만든다(4장 절차 ①~⑤의 앞부분).

uv run python -m ragkit.labs.make_evalset

① 구간 뽑기(시드 0) → ② gemini-3.8-flash로 후보 120개 합성 →
③ 인용 위치 계산 → ④ 규칙 필터 → 고르기 → ⑤ 검토 시트.
합성 응답은 cache/ch04-synth.jsonl에서 재생된다(책과 같으면 키 불필요).

만드는 파일(evalsets/):
  policy-v1-draft.jsonl·.meta.json   사람 검토 전 초안(점수는 우선 이것으로)
  review/policy-v1-review.csv·.md    검토 시트(CSV에 판정을 적는다)
  review/policy-v1-reserve.jsonl     예비 문항(버린 만큼 채움)
  review/policy-v1-candidates.jsonl  후보 전부와 탈락 이유
검토를 마치면 labs.freeze_evalset으로 policy-v1을 동결한다.
판정이 하나라도 든 검토 시트는 덮어쓰지 않고, 빈 시트를
review/<이름>-review-new.csv(.md)에 쓴다(--overwrite-review로 덮어씀).

장 끝 과제(내 문서 폴더, 사실표 없이):
uv run python -m ragkit.labs.make_evalset --docs my-docs --dry-run
uv run python -m ragkit.labs.make_evalset --docs my-docs --n 20 --yes
  → evalsets/own/<이름>-draft.jsonl, own/review/<이름>-review.csv(.md),
    캐시는 cache/own/<이름>-synth.jsonl. 문서 원문이 들어 있어
    evalsets/own/·cache/own/은 .gitignore에 있다(책 파일과 섞이지 않음)
"""

import argparse
import json
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path

from ragkit.config import SYNTH_MODEL
from ragkit.eval.evalset import (
    EVALSET_DIR, EvalItem, docs_hash, save_items, seed_items,
    write_evalset,
)
from ragkit.eval.filters import (
    DUPLICATE_COS, EASY_OVERLAP, duplicate_filter, lexical_overlap,
    rule_filters, tally,
)
from ragkit.eval.own_docs import (
    MAX_N, NO_FACTS, SYSTEM as OWN_SYSTEM, DocsError, Estimate, estimate,
    read_folder, sample_own_tasks,
)
from ragkit.eval.review_sheet import (
    NEW_QUOTA, read_review, select, to_item, write_csv, write_markdown,
)
from ragkit.eval.synth import (
    PLAN, SEED, prompt_hash, sample_tasks, synthesize,
)
from ragkit.facts import load_facts
from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import POLICY_DIR
from ragkit.llm import GeminiLLM
from ragkit.pipeline import read_docs

NAME = "policy-v1"
SYNTH_CACHE = "ch04-synth"
REVIEW_DIR = EVALSET_DIR / "review"
OWN_DIR = EVALSET_DIR / "own"  # 장 끝 과제 산출물(커밋하지 않음)
OWN_REVIEW_DIR = OWN_DIR / "review"
DEFAULT_N = 20  # 내 문서로 만들 때 후보 수(약 $0.02)


def synth_gemini() -> GeminiLLM:
    """합성은 답변 모델과 다른 모델로. 생각은 낮게, 출력은 JSON."""
    return GeminiLLM(SYNTH_MODEL, gen_config={
        "thinking_config": {"thinking_level": "low"},
        "response_mime_type": "application/json",
    })


def print_plan(tasks) -> None:
    kinds = Counter(t.type for t in tasks)
    real = sum(t.style == "real" for t in tasks)
    plan = ", ".join(f"{k} {kinds[k]}" for k in PLAN if kinds[k])
    print(f"[① 구간] 일 {len(tasks)}개({plan}), 실제 말투 {real}개, "
          f"시드 {SEED}")


def print_filters(cands) -> None:
    quotes = sum(len(c.quotes) for c in cands)
    found = sum(len(c.evidence) for c in cands)
    print(f"[③ 인용 위치] 인용 {quotes}개 중 {found}개를 원문에서 찾음")
    bands = Counter()
    for c in cands:
        if c.evidence and c.problem in (None, "② 너무 쉬움"):
            score = lexical_overlap(c.question, [e.quote for e in c.evidence])
            bands[min(int(score * 5), 4)] += 1
    print("[② 겹침 분포] " + ", ".join(
        f"{b / 5:.1f}~{(b + 1) / 5:.1f}: {bands[b]}" for b in range(5)))
    passed = sum(not c.problem for c in cands)
    reasons = ", ".join(f"{k} {v}" for k, v in tally(cands).items())
    print(f"[④ 필터] 통과 {passed} / {len(cands)}, 탈락 {reasons}")
    print(f"  (임계값: ② 2-gram 겹침 {EASY_OVERLAP} 이상, "
          f"③ 코사인 {DUPLICATE_COS} 이상, 이 데이터에서 고른 값)")
    for c in cands:
        if c.problem:
            print(f"  {c.task.id} {c.task.type:<5} {c.problem:<12} "
                  f"{c.question[:30]} {c.detail}".rstrip())


def print_selection(items: list[EvalItem], reserve) -> None:
    kinds = Counter(i.tags["type"] for i in items)
    real = sum(i.tags["style"] == "real" for i in items)
    seeds = sum(i.tags["source"] == "seed" for i in items)
    plan = ", ".join(f"{k} {kinds[k]}" for k in NEW_QUOTA)
    print(f"[고르기] 2장 {seeds} + 새 {len(items) - seeds} = {len(items)}"
          f"문항({plan}), 실제 말투 {real}, 예비 {len(reserve)}")


def save_candidates(path: Path, cands) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in cands:
            row = {"id": c.task.id, "type": c.task.type,
                   "style": c.task.style, "question": c.question,
                   "answer": c.answer, "quotes": c.quotes,
                   "problem": c.problem, "detail": c.detail}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def judged(path: Path) -> int:
    """검토 시트에서 판정 칸이 찬 줄 수(파일이 없으면 0)."""
    if not path.exists():
        return 0
    return sum(bool(r.get("판정", "").strip()) for r in read_review(path))


def review_path(name: str, overwrite: bool = False,
                folder: Path = REVIEW_DIR) -> Path:
    """검토 시트 CSV 경로. 판정이 든 시트는 덮어쓰지 않고 새 이름으로."""
    path = folder / f"{name}-review.csv"
    filled = judged(path)
    if overwrite or not filled:
        return path
    new = folder / f"{name}-review-new.csv"
    if judged(new):
        sys.exit(f"{path}와 {new}에 모두 판정이 있습니다.\n"
                 "  둘 중 하나를 옮기거나, 덮어쓰려면 "
                 "--overwrite-review를 붙이세요.")
    print(f"[검토 시트] 이미 검토한 시트가 있어(판정 {filled}개) 새 빈 "
          f"시트를 {new}(.md)에 씁니다.\n"
          f"  검토한 {path}는 그대로 둡니다"
          "(덮어쓰려면 --overwrite-review).")
    return new


def write_sheets(csv_path: Path, items, reserve, docs, title: str):
    write_csv(csv_path, items, reserve)
    write_markdown(csv_path.with_suffix(".md"), items, reserve, docs, title)


def make_policy(overwrite: bool = False) -> None:
    sheet = review_path(NAME, overwrite)
    table = load_facts()
    docs = {d.id: d for d in read_docs(POLICY_DIR)}
    seeds = seed_items(load_questions(), table, docs)
    llm = cached_gemini(SYNTH_CACHE, synth_gemini())
    tasks = sample_tasks(docs, table)
    print_plan(tasks)
    with friendly_errors():
        cands = synthesize(llm, tasks, docs)
        print(f"[② 합성] {SYNTH_MODEL} {len(cands)}회")
        rule_filters(cands, table)
        duplicate_filter(llm, cands, [s.question for s in seeds])
    print_filters(cands)
    passed = [to_item(c, table) for c in cands if not c.problem]
    chosen, reserve = select(passed, seeds)
    items = seeds + chosen
    print_selection(items, reserve)

    meta = {
        "status": "draft", "created": date.today().isoformat(),
        "synth_model": SYNTH_MODEL, "prompt_hash": prompt_hash(),
        "docs_hash": docs_hash(list(docs.values())), "seed": SEED,
        "candidates": len(cands), "passed": len(passed),
        "filters": {"easy_overlap": EASY_OVERLAP,
                    "duplicate_cos": DUPLICATE_COS},
        "reviewer": None,
    }
    path = write_evalset(f"{NAME}-draft", items, meta)
    save_items(REVIEW_DIR / f"{NAME}-reserve.jsonl", reserve)
    save_candidates(REVIEW_DIR / f"{NAME}-candidates.jsonl", cands)
    write_sheets(sheet, items, reserve, docs, f"{NAME} 검토 시트")
    print(f"[저장] {path}, {sheet}(.md)")
    print_cost(llm)


# ---- 장 끝 과제: 내 문서 폴더로

def check_name(name: str) -> str:
    """파일 이름에 쓸 이름(글자·숫자·-·_만)."""
    if not re.fullmatch(r"[\w-]+", name):
        sys.exit(f"이름에는 글자·숫자·-·_만 씁니다: {name!r}\n"
                 "  --name으로 이름을 정하세요(예: --name team-wiki).")
    return name


def print_docs(folder: Path, docs) -> None:
    skipped = sum(p.is_file() for p in folder.iterdir()) - len(docs)
    chars = sum(len(d.text) for d in docs.values())
    other = f"(다른 파일 {skipped}개는 건너뜀)" if skipped else ""
    print(f"[문서] {folder}: .md·.txt {len(docs)}개, {chars:,}자{other}")


def print_estimate(est: Estimate, model: str) -> None:
    print(f"[예상] 합성 {model} {est.calls}회(캐시 {est.cached}회), "
          f"중복 필터 임베딩 최대 {est.embed_calls}회")
    print(f"[예상] 입력 약 {est.input_tokens:,}토큰, 출력 약 "
          f"{est.output_tokens:,}토큰, 임베딩 약 {est.embed_tokens:,}토큰")
    print(f"[예상] 약 ${est.usd:.4f}(prices.toml 단가로 어림한 값)")
    if est.calls:
        print("[주의] 문서 글이 Gemini API로 나갑니다. 회사 밖으로 보내도 "
              "되는 문서만 쓰세요.")


def confirm() -> bool:
    """터미널이면 묻고, 아니면(노트북·스크립트) --yes를 요구한다."""
    if not sys.stdin.isatty():
        return False
    return input("진행할까요? [y/N] ").strip().lower() in ("y", "yes")


def make_own(folder: Path, name: str, n: int, yes: bool, dry: bool,
             overwrite: bool = False):
    """미리 보기 → 확인 → build_own. 확인 없이는 API를 부르지 않는다."""
    if not folder.is_dir():
        sys.exit(f"문서 폴더를 찾지 못했습니다: {folder}\n"
                 f"  지금 폴더({Path.cwd()}) 기준 경로나 절대 경로로 "
                 "적으세요.")
    try:
        docs = {d.id: d for d in read_folder(folder)}
        tasks = sample_own_tasks(docs, n)
    except DocsError as e:
        sys.exit(f"문서를 쓸 수 없습니다: {e}")
    print_docs(folder, docs)
    print_plan(tasks)
    sheet = review_path(name, overwrite, OWN_REVIEW_DIR)
    llm = cached_gemini(f"own/{name}-synth", synth_gemini())
    est = estimate(llm, tasks, docs)
    print_estimate(est, SYNTH_MODEL)
    if dry:
        print("[미리 보기] --dry-run이라 부르지 않고 멈춥니다(API 0회).")
        return
    if est.calls and not (yes or confirm()):
        sys.exit("부르지 않고 멈췄습니다. 진행하려면 --yes를 붙이세요.")
    build_own(llm, tasks, docs, folder, name, sheet)


def build_own(llm, tasks, docs, folder: Path, name: str,
              sheet: Path) -> None:
    """합성 → 필터 → 통과한 것 모두 초안으로(2장 문항·사실표 없음)."""
    with friendly_errors():
        cands = synthesize(llm, tasks, docs, OWN_SYSTEM)
        print(f"[② 합성] {SYNTH_MODEL} {len(cands)}회")
        rule_filters(cands, NO_FACTS)
        duplicate_filter(llm, cands, [])
    print_filters(cands)
    items = [to_item(c, NO_FACTS) for c in cands if not c.problem]
    kinds = Counter(i.tags["type"] for i in items)
    print(f"[초안] 통과한 {len(items)}문항 모두(" + ", ".join(
        f"{k} {v}" for k, v in kinds.items()) + "), 고르기·예비 없음")
    meta = {
        "status": "draft", "created": date.today().isoformat(),
        "docs": str(folder), "facts": None,
        "synth_model": SYNTH_MODEL, "prompt_hash": prompt_hash(),
        "system": OWN_SYSTEM,
        "docs_hash": docs_hash(list(docs.values())), "seed": SEED,
        "candidates": len(cands), "passed": len(items),
        "filters": {"easy_overlap": EASY_OVERLAP,
                    "duplicate_cos": DUPLICATE_COS},
        "reviewer": None,
    }
    path = write_evalset(f"{name}-draft", items, meta, OWN_DIR)
    save_candidates(OWN_REVIEW_DIR / f"{name}-candidates.jsonl", cands)
    write_sheets(sheet, items, [], docs, f"{name} 검토 시트")
    print(f"[저장] {path}, {sheet}(.md)")
    print_cost(llm)


def positive(text: str) -> int:
    n = int(text)
    if not 1 <= n <= MAX_N:
        raise argparse.ArgumentTypeError(f"1~{MAX_N} 사이로 적으세요")
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="평가 세트 초안 만들기")
    parser.add_argument("--docs", type=Path,
                        help="내 문서 폴더(.md·.txt). 없으면 책의 data/policy")
    parser.add_argument("--name", help="평가 세트 이름(기본: 폴더 이름)")
    parser.add_argument("--n", type=positive,
                        help=f"합성할 후보 수(기본 {DEFAULT_N})")
    parser.add_argument("--yes", action="store_true",
                        help="묻지 않고 API를 부른다")
    parser.add_argument("--dry-run", action="store_true",
                        help="예상 호출 수·비용만 찍고 멈춘다")
    parser.add_argument("--overwrite-review", action="store_true",
                        help="판정이 든 검토 시트도 빈 시트로 덮어쓴다")
    args = parser.parse_args()
    overwrite = args.overwrite_review
    if args.docs is None:
        if args.name or args.n or args.yes or args.dry_run:
            parser.error("--name·--n·--yes·--dry-run은 --docs와 함께 씁니다")
        make_policy(overwrite)
        return
    name = check_name(args.name or args.docs.resolve().name)
    n = args.n or DEFAULT_N
    make_own(args.docs, name, n, args.yes, args.dry_run, overwrite)


if __name__ == "__main__":
    main()
