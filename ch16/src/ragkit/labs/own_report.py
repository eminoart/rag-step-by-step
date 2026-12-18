"""내 문서로 기준선 대 바꾼 설정 하나를 재고 보고서를 쓴다(16장 끝).

uv run python -m ragkit.labs.own_report --name my-docs --change hybrid \
    --dry-run                                  # 키 없이 호출 수·비용만
uv run python -m ragkit.labs.own_report --name my-docs --change hybrid \
    --yes                                      # 실행(키·비용)

동결한 evalsets/own/<이름>.jsonl(labs.freeze_own)로 기준선(2부 기본)과
바꾼 칸을 같은 하네스로 재고, 결과를 찍기 전에 규칙을 먼저 찍는다.
임베딩 캐시는 cache/own/<이름>-embed.jsonl.gz, 실행 기록은
runs/<이름>/, 보고서는 reports/own-<이름>.md(모두 .gitignore 대상).
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ragkit.config import EMBED_MODEL
from ragkit.eval.bootstrap import N_RESAMPLES, SEED, bootstrap_ci
from ragkit.eval.evalset import (
    DocsChangedError, FrozenChangedError, check_docs, load_evalset,
)
from ragkit.eval.harness import answerable
from ragkit.eval.own_docs import DocsError, read_folder
from ragkit.eval.report import NAMES, make_run, save_run
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.make_evalset import OWN_DIR, check_name, confirm
from ragkit.labs.own_cells import (
    BASELINE, CHANGES, METRICS, Cell, Estimate, adopt, as_docs,
    embed_requests, estimate, make_chunks, paired, run_cell,
)

REPORTS_DIR = Path("reports")
RULE = (f"바꾼다 = 기준선 대비 {NAMES['hit@1']}·{NAMES['mrr@10']} 짝 차이 "
        "95% 구간의 아래 끝이 둘 다 0보다 큼"
        f"(같은 문항끼리 짝지은 부트스트랩 {N_RESAMPLES:,}번·시드 {SEED}). "
        "아니면 기준선 유지")


# ---- 평가 세트와 문서

def open_frozen(name: str):
    """동결본만 쓴다. 초안뿐이면 동결 명령을 알려 주고 멈춘다."""
    try:
        items, meta = load_evalset(name, OWN_DIR)
    except FileNotFoundError:
        hint = ""
        if (OWN_DIR / f"{name}-draft.jsonl").exists():
            hint = ("\n  초안만 있습니다. 검토 시트에 판정을 적고 "
                    f"labs.freeze_own --name {name} --reviewer …로 "
                    "먼저 동결하세요.")
        sys.exit(f"동결한 평가 세트를 찾지 못했습니다: "
                 f"{OWN_DIR}/{name}.jsonl{hint}")
    except FrozenChangedError as e:
        sys.exit(str(e))
    if meta.get("status") != "frozen":
        sys.exit(f"{name}은 동결본이 아닙니다(status {meta.get('status')}).")
    return items, meta


def open_docs(folder: Path, items, meta) -> list:
    if not folder.is_dir():
        sys.exit(f"문서 폴더를 찾지 못했습니다: {folder}")
    try:
        docs = read_folder(folder)
        check_docs(items, meta, docs)
    except DocsError as e:
        sys.exit(f"문서를 쓸 수 없습니다: {e}")
    except DocsChangedError as e:
        sys.exit(str(e))
    return as_docs(docs)


# ---- 찍기

def print_setup(name, meta, items, scored) -> None:
    print(f"[평가 세트] {name}: {len(items)}문항(동결 "
          f"{meta.get('reviewed')}, 검토 {meta.get('reviewer')}), "
          f"검색 지표는 답 있는 {len(scored)}문항")
    print(f"[규칙] 결과를 보기 전에 정한 규칙: {RULE}")


def print_estimate(est: Estimate) -> None:
    print(f"[예상] 임베딩 {EMBED_MODEL} {est.calls}회(캐시 "
          f"{est.cached}회), 약 {est.tokens:,}토큰, 약 ${est.usd:.4f}"
          "(prices.toml 단가로 어림한 값)")
    if est.calls:
        print("[주의] 문서 글과 질문이 Gemini API로 나갑니다. 회사 밖으로 "
              "보내도 되는 문서만 쓰세요.")


def ci_text(scores) -> str:
    ci = bootstrap_ci(scores)
    return f"{ci.mean:.2f} [{ci.low:.2f}, {ci.high:.2f}]"


def diff_text(ci) -> str:
    return f"{ci.mean:+.2f} [{ci.low:+.2f}, {ci.high:+.2f}]"


def score_lines(base: Cell, new: Cell, rows: dict, diffs) -> list[str]:
    lines = [f"| 지표 | {base.name} | {new.name} | 짝 차이 |",
             "|---|---|---|---|"]
    for m in METRICS:
        a = [r["scores"][m] for r in rows[base.name]]
        b = [r["scores"][m] for r in rows[new.name]]
        lines.append(f"| {NAMES[m]} | {ci_text(a)} | {ci_text(b)} | "
                     f"{diff_text(diffs[m])} |")
    return lines


def decision(new: Cell, diffs) -> str:
    """보고서 결정 한 줄."""
    if adopt(diffs):
        return f"{new.name}로 바꾼다(두 지표 모두 아래 끝 > 0)"
    low = [f"{NAMES[m]} 아래 끝 {diffs[m].low:+.2f}" for m in METRICS
           if diffs[m].low <= 0]
    return f"기준선 유지({', '.join(low)} ≤ 0)"


# ---- 보고서

@dataclass
class Result:
    name: str
    meta: dict
    items: list  # 동결본 전체
    scored: int  # 답 있는 문항 수
    docs: int
    new: Cell
    chunks: dict[str, int]  # 칸 이름 → 청크 수
    table: list[str]
    diffs: dict
    runs: list[Path]
    usd: float


def report_text(r: Result) -> str:
    """16장 reports/TEMPLATE.md 형식. (괄호) 칸은 독자가 채운다."""
    m, today = r.meta, date.today().isoformat()
    head = [
        f"# {r.name} 검색 개선 보고서", "",
        "<!-- labs.own_report가 쓴 초안. (괄호) 칸은 직접 채운다.",
        "     숫자와 결정은 고치지 않는다(결과를 본 뒤 규칙을 바꾸지 "
        "않는다). -->", "",
        f"실행일 {today} · 평가 세트 {r.name}(동결 {m.get('reviewed')}, "
        f"검토 {m.get('reviewer')}) · 임베딩 {EMBED_MODEL} · "
        "답·채점 없음(검색 지표만)", "",
        "## 한 쪽 요약", "",
        f"**결정** {decision(r.new, r.diffs)}", "",
        *r.table, "",
        f"- 데이터: {m.get('docs')}(문서 {r.docs}개). 청크 수 " + ", ".join(
            f"{k} {v}개" for k, v in r.chunks.items()) + ".",
        "- 점수 [95% 구간], 짝 차이는 바꾼 칸 − 기준선을 같은 문항끼리 "
        f"짝지은 부트스트랩({N_RESAMPLES:,}번·시드 {SEED}).",
        f"- 답 생성 비용은 재지 않았다. 이번 실행 임베딩 ${r.usd:.6f}"
        "(캐시에서 꺼낸 것은 0).", "",
    ]
    return "\n".join(head + body_lines(r)) + "\n"


def body_lines(r: Result) -> list[str]:
    m, n = r.meta, len(r.items)
    review = ", ".join(f"{k} {v}" for k, v in m.get("review", {}).items())
    kept = "바꾼 것" if adopt(r.diffs) else "재 보고 넣지 않은 결정"
    return [
        "## 1. 문제", "",
        "(누가 어떤 질문을 하는데 무엇이 틀렸나. 실제 질문 한두 개)", "",
        "## 2. 잰 것", "",
        f"- 평가 세트: 4장 절차(합성 {m.get('synth_model')} → 규칙 필터 → "
        f"사람 검토 {review}) → 동결 {m.get('reviewed')}. {n}문항, "
        f"검색 지표는 답 있는 {r.scored}문항",
        "- 지표: Hit@1·MRR@10(근거 구간을 덮은 청크로 셈, 규칙)",
        f"- 판정 규칙: {RULE}. labs.own_report가 결과 전에 찍은 규칙", "",
        "## 3. 바꾼 것과 버린 대안", "",
        f"### {kept}", "",
        "| 재 본 것 | 결과(결과 전 규칙) | 출처 |", "|---|---|---|",
        f"| {r.new.name} | {decision(r.new, r.diffs)} | "
        f"{r.runs[-1].as_posix()} |", "",
        "## 4. 남은 한계", "",
        "- 답 정확도(정답성)는 재지 않았다. 검색 지표만 보았다",
        f"- 답 있는 문항 {r.scored}개로 잰 구간이다. 문항이 적으면 "
        "구간이 넓어 작은 차이는 가르지 못한다",
        "- (그 밖에 재지 못했거나 넘긴 것)", "",
        "## 출처", "",
        "- 숫자: " + ", ".join(p.as_posix() for p in r.runs),
        f"- 평가 세트: {OWN_DIR.as_posix()}/{r.name}.jsonl"
        f"(파일 해시 {m['file_hash'][:12]})",
        "- 판정 규칙: ragkit/labs/own_cells.py adopt()",
    ]


# ---- 실행

def measure(name, meta, items, docs, change: str, llm) -> Result:
    scored, new = answerable(items), CHANGES[change]
    rows, chunks, runs = {}, {}, []
    with friendly_errors():
        for cell, tag in ((BASELINE, "baseline"), (new, change)):
            pieces, rows[cell.name] = run_cell(cell, llm, docs, scored)
            chunks[cell.name] = len(pieces)
            config = {"cell": cell.name, "chunks": cell.chunks.name(),
                      "hybrid": cell.hybrid, "embed_model": EMBED_MODEL}
            run = make_run(f"own-{tag}", rows[cell.name], meta, config)
            runs.append(save_run(run))
    diffs = paired(rows[BASELINE.name], rows[new.name])
    table = score_lines(BASELINE, new, rows, diffs)
    usd = llm.costs.summary()["usd"]
    return Result(name, meta, items, len(scored), len(docs), new, chunks,
                  table, diffs, runs, usd)


def main() -> None:
    parser = argparse.ArgumentParser(description="내 문서로 보고서")
    parser.add_argument("--name", required=True,
                        help="동결한 평가 세트(evalsets/own/<이름>.jsonl)")
    parser.add_argument("--change", required=True, choices=list(CHANGES),
                        help="바꿀 설정 하나: hybrid(8장 RRF), "
                        "chunk-800·chunk-300(7장 청크 크기)")
    parser.add_argument("--docs", type=Path,
                        help="문서 폴더(기본: 초안을 만든 폴더)")
    parser.add_argument("--yes", action="store_true",
                        help="묻지 않고 API를 부른다")
    parser.add_argument("--dry-run", action="store_true",
                        help="예상 호출 수·비용만 찍고 멈춘다")
    parser.add_argument("--overwrite", action="store_true",
                        help="이미 있는 보고서를 덮어쓴다")
    args = parser.parse_args()
    name, new = check_name(args.name), CHANGES[args.change]
    out = REPORTS_DIR / f"own-{name}.md"
    if out.exists() and not args.overwrite and not args.dry_run:
        sys.exit(f"{out}이 이미 있습니다. 손으로 채운 칸을 옮겨 두고 "
                 "--overwrite를 붙이세요.")

    items, meta = open_frozen(name)
    docs = open_docs(args.docs or Path(meta["docs"]), items, meta)
    scored = answerable(items)
    print_setup(name, meta, items, scored)
    llm = cached_gemini(f"own/{name}-embed", compact=True, gz=True)
    requests = []
    for cell in (BASELINE, new):
        chunks = make_chunks(cell, docs)
        print(f"[칸] {cell.name}: {cell.chunks.name()}"
              f"{' + BM25 RRF' if cell.hybrid else ''}, "
              f"청크 {len(chunks)}개")
        requests += embed_requests(chunks, scored)
    est = estimate(llm, requests)
    print_estimate(est)
    if args.dry_run:
        print("[미리 보기] --dry-run이라 부르지 않고 멈춥니다(API 0회).")
        return
    if est.calls and not (args.yes or confirm()):
        sys.exit("부르지 않고 멈췄습니다. 진행하려면 --yes를 붙이세요.")

    result = measure(name, meta, items, docs, args.change, llm)
    print("\n".join(result.table))
    print(f"[판정] {new.name}: {decision(new, result.diffs)}")
    REPORTS_DIR.mkdir(exist_ok=True)
    out.write_text(report_text(result), "utf-8")
    print(f"[저장] {', '.join(p.as_posix() for p in result.runs)}")
    print(f"[보고서] {out}")
    print_cost(llm)


if __name__ == "__main__":
    main()
