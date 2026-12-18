"""실행 기록과 점수표(4장 6단계: 평균만. 구간과 비교는 7·8단계).

실행 기록은 runs/<평가 세트>/<실행일>-<이름>.json 하나다(설정·평가 세트
버전·문항별 순위·지표). 점수표는 Markdown 표로 찍는다.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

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
    """지표마다 문항 평균."""
    out = {}
    for metric in METRICS:
        scores = [r["scores"][metric] for r in rows]
        out[metric] = {"mean": sum(scores) / len(scores)}
    return out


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
    return f"{ci['mean']:.2f}"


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
    lines = ["| 지표 | 점수 |", "|---|---|"]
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
    names = " | ".join(NAMES[m] for m in metrics)
    lines = [f"| {GROUPS[key]} | 문항 | {names} |",
             "|---|---|" + "---|" * len(metrics)]
    for name, rows in groups.items():
        cells = [f"{sum(r[m] for r in rows) / len(rows):.2f}"
                 for m in metrics]
        lines.append(f"| {name} | {len(rows)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
