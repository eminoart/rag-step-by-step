"""실행 기록과 점수표(4장, v1).

uv run python -m ragkit.eval.report runs/policy-v1/2026-12-10-v0.json
uv run python -m ragkit.eval.report <이번 실행> --base <비교할 실행>

실행 기록은 runs/<평가 세트>/<실행일>-<이름>.json 하나다(설정·평가 세트
버전·문항별 순위·지표). 점수표는 Markdown 표로 찍는다. 평가 세트가
다르면 점수를 나란히 놓지 않고 경고만 한다(다른 시험지의 점수라서).
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from ragkit.eval.bootstrap import bootstrap_ci, paired_diff_ci

RUNS_DIR = Path("runs")
# 앞 둘이 대표 지표(결정 day4-9), 나머지는 함께 본다
METRICS = ("mrr@10", "hit@1", "recall@1", "recall@5", "recall@10",
           "ndcg@10", "doc@5")
NAMES = {"hit@1": "Hit@1", "recall@1": "Recall@1", "recall@3": "Recall@3",
         "recall@5": "Recall@5", "recall@10": "Recall@10",
         "mrr@10": "MRR@10", "ndcg@10": "nDCG@10", "doc@5": "문서@5"}


def make_run(name: str, rows: list[dict], evalset: dict,
             config: dict) -> dict:
    """문항별 줄(rows)에 머리 정보와 평균·95% 구간을 붙인다."""
    now = datetime.now(timezone.utc)
    return {
        "name": name,
        "created_at": now.isoformat(timespec="seconds"),
        "date": now.astimezone().date().isoformat(),
        "evalset": {k: evalset.get(k) for k in
                    ("name", "status", "file_hash", "counts")},
        "config": config,
        "summary": summarize(rows),
        "rows": rows,
    }


def summarize(rows: list[dict]) -> dict:
    """지표마다 평균과 부트스트랩 구간. 반올림은 찍을 때 한 번만."""
    return {metric: summary_of([r["scores"][metric] for r in rows])
            for metric in METRICS}


def summary_of(scores: list[float]) -> dict:
    ci = bootstrap_ci(scores)
    return {"mean": ci.mean, "low": ci.low, "high": ci.high}


def save_run(run: dict, root: Path = RUNS_DIR) -> Path:
    path = root / run["evalset"]["name"] / f"{run['date']}-{run['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run, ensure_ascii=False, indent=1) + "\n",
                    "utf-8")
    return path


def load_run(path: Path) -> dict:
    return json.loads(Path(path).read_text("utf-8"))


def previous_run(path: Path) -> Path | None:
    """같은 평가 세트 폴더에서 이 실행 바로 앞에 만든 실행."""
    this = load_run(path)["created_at"]
    older = []
    for other in Path(path).parent.glob("*.json"):
        when = load_run(other)["created_at"]
        if other != Path(path) and when < this:
            older.append((when, other))
    return max(older)[1] if older else None


# ---- 표

def fmt(ci: dict) -> str:
    return f"{ci['mean']:.2f} [{ci['low']:.2f}, {ci['high']:.2f}]"


def header(run: dict) -> list[str]:
    es, cfg = run["evalset"], run["config"]
    c = es.get("counts") or {}
    lines = [
        f"[평가 세트] {es['name']}: {c.get('items')}문항 중 답 있음 "
        f"{len(run['rows'])}문항으로 잼(답 없음 {c.get('unanswerable')}"
        "문항은 검색 지표에서 뺌)",
        f"[설정] {run['name']}: {cfg['model']} {cfg['dim']}차원, 청크 "
        f"{cfg['chunk_size']}자·겹침 {cfg['chunk_overlap']}자, "
        f"정답 기준 {cfg['min_cover']:.0%}, 실행 {run['date']}",
    ]
    if es.get("status") == "draft":
        lines.append(f"[주의] {es['name']}은 사람 검토 전 초안입니다. "
                     "검토 뒤 숫자가 바뀔 수 있습니다.")
    return lines


def score_table(run: dict) -> str:
    lines = ["| 지표 | 점수 [95% 구간] |", "|---|---|"]
    for metric in METRICS:
        lines.append(f"| {NAMES[metric]} | {fmt(run['summary'][metric])} |")
    return "\n".join(lines)


def k_curve(run: dict) -> str:
    """k = 1~10의 평균 Recall 한 줄(k를 고를 때 본다)."""
    rows = run["rows"]
    means = [sum(r["scores"][f"recall@{k}"] for r in rows) / len(rows)
             for k in range(1, 11)]
    return " ".join(f"{k}:{m:.2f}" for k, m in enumerate(means, 1))


GROUPS = {"type": "유형", "style": "말투", "source": "출처"}
GROUP_METRICS = ("mrr@10", "hit@1", "recall@5")


def group_table(run: dict, key: str,
                metrics: tuple[str, ...] = GROUP_METRICS) -> str:
    """유형별(key="type")·말투별(key="style") 점수."""
    groups: dict[str, list[dict]] = {}
    for row in run["rows"]:
        groups.setdefault(row[key], []).append(row["scores"])
    names = " | ".join(f"{NAMES[m]} [95% 구간]" for m in metrics)
    lines = [f"| {GROUPS[key]} | 문항 | {names} |",
             "|---|---|" + "---|" * len(metrics)]
    for name, rows in groups.items():
        cells = [fmt(summary_of([r[m] for r in rows])) for m in metrics]
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def same_evalset(base: dict, new: dict) -> bool:
    a, b = base["evalset"], new["evalset"]
    return (a["name"], a["file_hash"]) == (b["name"], b["file_hash"])


def compare_table(base: dict, new: dict) -> str:
    """두 실행을 나란히. 차이 구간은 같은 문항끼리 짝지어 낸다."""
    if not same_evalset(base, new):
        return (f"[경고] 평가 세트가 다릅니다: {base['evalset']['name']} "
                f"대 {new['evalset']['name']}. 점수를 비교하지 않습니다.")
    old = {r["id"]: r for r in base["rows"]}
    lines = [f"| 지표 | {base['name']} | {new['name']} | 차이 "
             "[95% 구간] | 판단 |", "|---|---|---|---|---|"]
    for metric in METRICS:
        a = [old[r["id"]]["scores"][metric] for r in new["rows"]]
        b = [r["scores"][metric] for r in new["rows"]]
        d = paired_diff_ci(a, b)
        verdict = "차이 보임" if d.excludes_zero() else "구분 안 됨"
        lines.append(
            f"| {NAMES[metric]} | {base['summary'][metric]['mean']:.2f} | "
            f"{new['summary'][metric]['mean']:.2f} | {d.mean:+.3f} "
            f"[{d.low:+.3f}, {d.high:+.3f}] | {verdict} |")
    return "\n".join(lines)


def print_report(run: dict, base: dict | None = None) -> None:
    print("\n".join(header(run)))
    print(score_table(run))
    if base is not None:
        print(f"\n[비교] {base['name']}({base['date']}) → "
              f"{run['name']}({run['date']})")
        print(compare_table(base, run))


def main() -> None:
    parser = argparse.ArgumentParser(description="점수표와 비교")
    parser.add_argument("run", type=Path)
    parser.add_argument("--base", type=Path,
                        help="비교할 실행(빼면 같은 폴더의 바로 앞 실행)")
    args = parser.parse_args()
    if not args.run.exists():
        sys.exit(f"실행 기록을 찾지 못했습니다: {args.run}")
    base_path = args.base or previous_run(args.run)
    base = load_run(base_path) if base_path else None
    print_report(load_run(args.run), base)


if __name__ == "__main__":
    main()
