"""다시 고르기(9장): 크로스 인코더로 후보를 다시 줄 세운다.

뜻 검색(3장)은 질문과 청크를 따로 벡터로 만든 뒤 견준다(바이 인코더).
크로스 인코더는 (질문, 청크) 한 쌍을 함께 읽고 점수 하나를 낸다.
더 정확할 수 있지만 쌍마다 모델을 돌려야 해서 후보 몇십 개에만 쓴다.

점수와 걸린 시간은 cache/ch09-rerank.jsonl에 남긴다. 같은 후보면
모델 없이 재생한다. live=True면 이 장비에서 다시 재고 저장하지 않는다.
"""

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ragkit.cache import request_key
from ragkit.search.hybrid import Ranked


@dataclass(frozen=True)
class Model:
    name: str
    revision: str  # 모델 버전 고정(3장 bge-m3와 같은 방식)
    label: str


SMALL = Model("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
              "1427fd652930e4ba29e8149678df786c240d8825", "리랭커 A")
LARGE = Model("BAAI/bge-reranker-v2-m3",
              "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e", "리랭커 B")
BATCH = 32  # 한 번에 모델에 넣는 쌍 수(라이브러리 기본값)
MAX_LENGTH = 512  # 질문 + 청크 토큰 상한(이 장 청크는 최대 약 300토큰)
CACHE = Path("cache/ch09-rerank.jsonl")

INSTALL_HELP = """\
sentence-transformers가 설치되어 있지 않습니다.
  uv sync --locked --group open
으로 설치한 뒤 다시 실행하세요(3장 선택 절과 같은 그룹, 약 1.2GB)."""
DOWNLOAD_HELP = """\
리랭커 모델을 불러오지 못했습니다: {error}
  처음 실행할 때 huggingface.co에서 모델을 내려받습니다
  (리랭커 A 약 0.5GB, 리랭커 B 약 2.3GB). 접속이 막히면 캐시로만
  재생하세요(--live 없이 실행)."""


class RerankerError(RuntimeError):
    """설치·내려받기 문제(긴 오류 대신 안내만 찍는다)."""


@dataclass(frozen=True)
class Scored:
    scores: list[float]  # 후보 차례대로
    seconds: float  # 이 질문 하나를 다시 고르는 데 걸린 시간
    device: str  # 잰 장비(예: cpu×4, Tesla T4)


class Reranker:
    """크로스 인코더 + 점수 캐시. device는 cpu 또는 cuda."""

    def __init__(self, model: Model, path: Path = CACHE,
                 live: bool = False, device: str = "cpu"):
        self.model, self.path = model, path
        self.live, self.device = live, device
        self.records = load_records(path)
        self.encoder = None
        self.load_seconds = None  # 모델 불러오기(처음 한 번)
        self.calls = 0  # 모델을 실제로 돌린 횟수

    def rerank(self, query: str, candidates: Ranked,
               chunks: list) -> tuple[Ranked, Scored]:
        """후보를 크로스 인코더 점수 순으로(같으면 원래 차례)."""
        texts = [chunks[n].text for n, _ in candidates]
        scored = self.score(query, texts)
        pairs = zip(candidates, scored.scores)
        new = [(n, s) for (n, _), s in pairs]
        return sorted(new, key=lambda x: -x[1]), scored

    def score(self, query: str, texts: list[str]) -> Scored:
        key = self.key(query, texts)
        if not self.live and key in self.records:
            r = self.records[key]
            return Scored(r["scores"], r["seconds"], r["device"])
        encoder = self.load()
        start = time.perf_counter()
        scores = encoder.predict([(query, t) for t in texts],
                                 batch_size=BATCH, show_progress_bar=False)
        seconds = round(time.perf_counter() - start, 4)
        self.calls += 1
        scored = Scored([float(s) for s in scores], seconds,
                        device_name(self.device))
        if not self.live:
            self.save(key, query, scored)
        return scored

    def key(self, query: str, texts: list[str]) -> str:
        return request_key({
            "kind": "rerank", "model": self.model.name,
            "revision": self.model.revision, "device": self.device,
            "batch": BATCH, "max_length": MAX_LENGTH,
            "query": query, "texts": texts,
        })

    def load(self):
        """모델을 처음 쓸 때 한 번만 불러온다(불러오는 시간은 따로)."""
        if self.encoder is None:
            start = time.perf_counter()
            self.encoder = open_encoder(self.model, self.device)
            # 첫 호출의 준비 시간이 첫 질문 지연에 섞이지 않게
            self.encoder.predict([("준비", "준비")])
            self.load_seconds = round(time.perf_counter() - start, 1)
        return self.encoder

    def save(self, key: str, query: str, scored: Scored) -> None:
        record = {"key": key, "kind": "rerank", "model": self.model.name,
                  "revision": self.model.revision, "input": query[:60],
                  "scores": scored.scores, "seconds": scored.seconds,
                  "device": scored.device, "created_at": now()}
        append_record(self.path, record)
        self.records[key] = record


def open_encoder(model: Model, device: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise RerankerError(INSTALL_HELP) from None
    try:
        return CrossEncoder(model.name, revision=model.revision or None,
                            device=device, max_length=MAX_LENGTH)
    except OSError as e:  # 접속 실패·디스크 부족 등
        first = str(e).splitlines()[0]
        raise RerankerError(DOWNLOAD_HELP.format(error=first)) from None


def device_name(device: str) -> str:
    try:
        import torch
    except ImportError:  # 가짜 모델로 시험할 때
        return device
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return f"cpu×{torch.get_num_threads()}"


# ---- 캐시 파일(한 줄 = 질문 하나)

def load_records(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    lines = path.read_text("utf-8").splitlines()
    records = [json.loads(ln) for ln in lines if ln.strip()]
    return {r["key"]: r for r in records}


def append_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
