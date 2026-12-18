"""사람 라벨(6장): 표본 고르기 → 라벨 시트 → 라벨 읽기.

7·12·14장에서 새 평가 세트로 사람 표본을 다시 매길 때도 이 파일을
쓴다. 시트에는 채점기 결과와 표본 묶음을 싣지 않는다(라벨이 쏠리지
않게). 묶음·보정/확인 나눔은 따로 둔 표본 파일에만 적는다.
"""

import csv
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from ragkit.eval.answer_metrics import FAITH_LABELS, NOT_APPLICABLE
from ragkit.eval.judge import CORRECT, RUBRIC, WRONG

SEED = 0
CALIBRATE, VALIDATE = "보정", "확인"
COLUMNS = ["번호", "id", "질문", "기대 답", "답", "인용 청크", "정답성",
           "충실도", "이유"]
CORRECT_LABELS = (CORRECT, WRONG)
FAITH_CHOICES = FAITH_LABELS + (NOT_APPLICABLE,)
HOW_TO = [
    "- 판정은 CSV(같은 이름의 .csv)의 정답성·충실도·이유 칸에 적습니다. "
    "이 md는 읽기용입니다.",
    f"- 정답성은 {CORRECT}·{WRONG} 중 하나, 충실도는 "
    f"{'·'.join(FAITH_CHOICES)} 중 하나입니다.",
    f"- 거절한 답은 충실도에 '{NOT_APPLICABLE}'을 적습니다(주장이 없음).",
    "- 이유는 한 줄이면 됩니다. 틀림·일부·아님이면 무엇이 빠졌거나 "
    "다른지 적습니다.",
    "- 다른 사람의 시트나 채점기 결과를 보지 않고 매깁니다.",
]


# ---- 표본 고르기

def draw(
    pools: dict[str, list[str]], quota: dict[str, int],
    must: tuple[str, ...] = (), seed: int = SEED,
) -> dict[str, list[str]]:
    """묶음마다 quota만큼 뽑는다. must는 그 묶음에 먼저 넣는다.

    앞 묶음에서 뽑힌 문항은 뒤 묶음 후보에서 뺀다(겹치지 않게).
    """
    rng = np.random.default_rng(seed)
    taken: set[str] = set()
    out = {}
    for group, n in quota.items():
        pool = sorted(set(pools[group]) - taken)
        fixed = [i for i in must if i in pool][:n]
        rest = [i for i in pool if i not in fixed]
        if len(fixed) + len(rest) < n:
            raise ValueError(f"{group}: 후보 {len(pool)}개로 {n}개를 "
                             "뽑을 수 없음")
        extra = rng.choice(rest, n - len(fixed), replace=False)
        out[group] = fixed + sorted(str(i) for i in extra)
        taken |= set(out[group])
    return out


def split(
    sample: dict[str, list[str]], n_calibrate: int,
    keep: tuple[str, ...] = (), seed: int = SEED,
) -> dict[str, str]:
    """묶음 비율대로 보정용 n_calibrate개, 나머지는 확인용.

    keep에 든 문항은 확인용에 남긴다(보정에 쓰면 그 문항으로는 잴 수
    없다). 묶음마다 보정 몫 = 묶음 크기 × n/전체(반올림, 합을 맞춤).
    """
    rng = np.random.default_rng(seed)
    total = sum(len(ids) for ids in sample.values())
    shares = {g: Fraction(len(ids) * n_calibrate, total)
              for g, ids in sample.items()}  # 분수로: 동점을 정확히
    counts = {g: int(s) for g, s in shares.items()}
    by_rest = sorted(shares, key=lambda g: counts[g] - shares[g])
    for g in by_rest[: n_calibrate - sum(counts.values())]:
        counts[g] += 1  # 소수점 아래가 큰 묶음부터 하나씩
    where = {}
    for group, ids in sample.items():
        free = [i for i in ids if i not in keep]
        chosen = set(rng.choice(free, counts[group], replace=False))
        for i in ids:
            where[i] = CALIBRATE if i in chosen else VALIDATE
    return where


def sheet_order(ids: list[str], seed: int = SEED) -> list[str]:
    """묶음이 드러나지 않게 섞은 순서."""
    rng = np.random.default_rng(seed)
    return [str(i) for i in rng.permutation(sorted(ids))]


# ---- 시트 쓰기

def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않게(4장 검토 시트와 같음)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: list[dict], title: str,
                   notes: list[str] = ()) -> None:
    lines = [f"# {title}", "", *HOW_TO, *notes, "", "## 채점 기준(4줄)",
             ""]
    lines += [f"{n}. {line}" for n, line in enumerate(RUBRIC, 1)]
    lines += ["", f"## 문항 ({len(rows)}개)", ""]
    for row in rows:
        lines += [f"### {row['번호']}. {row['id']}", "",
                  f"- 질문: {row['질문']}", f"- 기대 답: {row['기대 답']}",
                  f"- 답: {row['답']}", "- 인용 청크:", ""]
        lines += [f"  > {ln}" if ln else "  >"
                  for ln in row["인용 청크"].splitlines()]
        lines += ["", *label_lines(row), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", "utf-8")


def label_lines(row: dict) -> list[str]:
    """빈 줄은 고를 칸, 매긴 줄은 그 라벨(7장 세 번째 모델 시트)."""
    if not (row["정답성"] or row["충실도"]):
        return [f"- 정답성: [ ] {CORRECT}  [ ] {WRONG}",
                "- 충실도: " + "  ".join(f"[ ] {c}"
                                       for c in FAITH_CHOICES),
                "- 이유: "]
    return [f"- 정답성: {row['정답성']}", f"- 충실도: {row['충실도']}",
            f"- 이유: {row['이유']}"]


def save_sample(path: Path, sample: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample, ensure_ascii=False, indent=1)
                    + "\n", "utf-8")


def load_sample(path: Path) -> dict:
    return json.loads(path.read_text("utf-8"))


# ---- 라벨 읽기

class LabelError(ValueError):
    """시트에 정해진 값이 아닌 라벨이 있을 때."""


@dataclass(frozen=True)
class Label:
    correct: str  # "맞음"·"틀림", 아직 안 매겼으면 ""
    faith: str  # FAITH_CHOICES 중 하나, 또는 ""
    reason: str

    def done(self) -> bool:
        return bool(self.correct and self.faith)


def read_labels(path: Path) -> dict[str, Label]:
    """id → 라벨. 빈칸은 ""로 두고, 틀린 값은 LabelError."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    labels, bad = {}, []
    for row in rows:
        correct = row["정답성"].strip()
        faith = row["충실도"].strip()
        if correct not in CORRECT_LABELS + ("",):
            bad.append(f"{row['id']} 정답성 '{correct}'")
        if faith not in FAITH_CHOICES + ("",):
            bad.append(f"{row['id']} 충실도 '{faith}'")
        labels[row["id"]] = Label(correct, faith, row["이유"].strip())
    if bad:
        raise LabelError(
            f"{path}: 정해진 값이 아닙니다: " + ", ".join(bad)
            + f"\n  정답성: {'·'.join(CORRECT_LABELS)}, 충실도: "
            + "·".join(FAITH_CHOICES) + " (빈칸은 아직 안 매김)")
    return labels
