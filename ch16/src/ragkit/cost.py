"""호출마다 토큰과 추정 비용(달러)을 남기는 비용 로그."""

import json
import tomllib
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

from ragkit.llm import Usage

PER_TOKENS = 1_000_000  # 가격표 단위: 100만 토큰당


def load_prices(on: str | None = None) -> dict[str, dict[str, float]]:
    """패키지 안의 prices.toml을 읽는다.
    on(예: "2027-01-01")을 주면 그날부터 바뀌는 단가를 덮어쓴다(10장)."""
    text = files("ragkit").joinpath("prices.toml").read_text("utf-8")
    table = tomllib.loads(text)
    prices = dict(table["models"])
    for day, change in sorted(table.get("from", {}).items()):
        if on is not None and day <= on:
            prices |= change["models"]
    return prices


def estimate_usd(model: str, usage: Usage, prices: dict) -> float:
    """토큰 수 × 단가. 토큰 수를 모르면 0으로 센다."""
    if model not in prices:
        raise ValueError(f"가격표(prices.toml)에 없는 모델: {model}")
    price = prices[model]
    input_cost = (usage.input_tokens or 0) * price["input"]
    output_cost = (usage.output_tokens or 0) * price["output"]
    return (input_cost + output_cost) / PER_TOKENS


@dataclass(frozen=True)
class CostEntry:
    kind: str  # generate 또는 embed
    model: str
    cached: bool
    seconds: float
    input_tokens: int | None
    output_tokens: int | None
    usd: float
    cached_tokens: int = 0  # 15장: 서버 암묵 캐시 입력(보고만)


class CostLog:
    """메모리에 모으고, 경로를 주면 JSONL로도 남긴다."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self.prices = load_prices()
        self.entries: list[CostEntry] = []

    def add(
        self, kind: str, model: str, usage: Usage,
        *, cached: bool, seconds: float,
    ) -> CostEntry:
        # 캐시에서 꺼낸 답은 돈이 들지 않는다
        usd = 0.0 if cached else estimate_usd(model, usage, self.prices)
        entry = CostEntry(
            kind, model, cached, round(seconds, 3),
            usage.input_tokens, usage.output_tokens, usd,
            usage.cached_tokens or 0,
        )
        self.entries.append(entry)
        if self.path is not None:
            self._append(entry)
        return entry

    def _append(self, entry: CostEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = asdict(entry) | {"at": _now()}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def summary(self) -> dict:
        """API 호출 수·캐시 수·토큰 합·추정 비용 합."""
        api = [e for e in self.entries if not e.cached]
        return {
            "api_calls": len(api),
            "cache_hits": len(self.entries) - len(api),
            "input_tokens": sum(e.input_tokens or 0 for e in api),
            "output_tokens": sum(e.output_tokens or 0 for e in api),
            "usd": sum(e.usd for e in api),
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
