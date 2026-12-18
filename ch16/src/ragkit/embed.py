"""임베딩 모델 고르기(11장): 같은 검색에서 모델만 바꾼다.

다른 오픈 모델을 재 보려면 OpenModel 한 줄을 더한다(설정 한 줄).
  gemini      gemini-embedding-2 3,072차원(2부 기본, API)
  gemini-768  같은 벡터의 앞 768개만(3장 잘라 쓰기, 참고 칸)
  bge-m3      BAAI/bge-m3(오픈·큰, 3장과 같은 리비전)
  e5-small    intfloat/multilingual-e5-small(오픈·작은)

오픈 모델의 벡터와 색인 시간은 cache/ch11-open/<이름>.npz에 남긴다.
같은 글이면 모델 없이 재생하고, 글이 바뀌면 다시 임베딩한다.
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ragkit.rerank import device_name
from ragkit.search import normalize

OPEN_CACHE = Path("cache/ch11-open")
BATCH = 16  # 한 번에 모델에 넣는 글 수

INSTALL_HELP = """\
sentence-transformers가 설치되어 있지 않습니다.
  uv sync --locked --group open
으로 설치한 뒤 다시 실행하세요(3장 선택 절과 같은 그룹, 약 1.2GB)."""
DOWNLOAD_HELP = """\
임베딩 모델을 불러오지 못했습니다: {error}
  처음 실행할 때 huggingface.co에서 모델을 내려받습니다
  (e5-small 약 0.5GB, bge-m3 약 2.3GB). 접속이 막히면 학습은
  코랩에서 하고, 표는 저장소의 cache/ch11-*로 재생하세요
  (labs.embed_compare·labs.finetune_report는 모델 없이 됩니다)."""


class OpenModelError(RuntimeError):
    """설치·내려받기 문제(긴 오류 대신 안내만 찍는다)."""


@dataclass(frozen=True)
class OpenModel:
    key: str  # 표와 캐시 파일에 쓰는 짧은 이름
    name: str  # Hugging Face 이름 또는 학습한 모델 폴더
    revision: str | None  # 모델 버전 고정(학습한 모델은 None)
    query_prefix: str = ""  # 질문 앞에 붙이는 말
    doc_prefix: str = ""  # 청크 앞에 붙이는 말
    dim: int = 0


BGE_M3 = OpenModel("bge-m3", "BAAI/bge-m3",
                   "5617a9f61b028005a4858fdac845db406aefb181", dim=1024)
# e5는 접두어가 없으면 점수가 떨어진다(모델 카드)
E5_SMALL = OpenModel("e5-small", "intfloat/multilingual-e5-small",
                     "614241f622f53c4eeff9890bdc4f31cfecc418b3",
                     "query: ", "passage: ", 384)


@dataclass(frozen=True)
class ApiModel:
    key: str
    dim: int  # 3,072를 받아 앞 dim개만 쓴다(MRL)


GEMINI = ApiModel("gemini", 3072)
GEMINI_768 = ApiModel("gemini-768", 768)


def tuned(base: OpenModel, key: str, folder: Path) -> OpenModel:
    """학습한 모델: 이름은 폴더, 접두어·차원은 원 모델 그대로."""
    return OpenModel(key, str(folder), None, base.query_prefix,
                     base.doc_prefix, base.dim)


# ---- 오픈 모델 벡터(캐시 재생, 없으면 모델로)

@dataclass
class OpenVectors:
    chunks: np.ndarray  # 청크 벡터(길이 1)
    queries: np.ndarray  # 질문 벡터(길이 1)
    index_seconds: float  # 청크 전부를 임베딩한 시간(색인 시간)
    device: str


def open_vectors(model: OpenModel, chunks: list[str],
                 questions: list[str], fresh: bool = False) -> OpenVectors:
    """캐시에 같은 글의 벡터가 있으면 재생, 없으면(또는 fresh) 잰다."""
    path = OPEN_CACHE / f"{model.key}.npz"
    texts_hash = digest(model, chunks, questions)
    if not fresh and path.exists():
        saved = load_vectors(path)
        if saved[0] == texts_hash:
            return saved[1]
    found = encode_all(load_model(model), model, chunks, questions)
    save_vectors(path, texts_hash, found)
    return found


def encode_all(encoder, model: OpenModel, chunks: list[str],
               questions: list[str]) -> OpenVectors:
    start = time.perf_counter()
    docs = encode(encoder, [model.doc_prefix + t for t in chunks])
    seconds = round(time.perf_counter() - start, 1)
    queries = encode(encoder, [model.query_prefix + q for q in questions])
    return OpenVectors(docs, queries, seconds, device_name(device()))


def encode(encoder, texts: list[str]) -> np.ndarray:
    vectors = encoder.encode(texts, batch_size=BATCH,
                             show_progress_bar=False)
    return normalize(np.asarray(vectors, dtype=np.float32))


def device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model: OpenModel):
    # bge-m3 리비전에는 pytorch_model.bin만 있다. safetensors 변환본을
    # 뒤에서 하나 더 내려받지 않게 막는다(3장과 같음)
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise OpenModelError(INSTALL_HELP) from None
    try:
        return SentenceTransformer(model.name, revision=model.revision,
                                   device=device())
    except OSError as e:  # 접속 실패·디스크 부족 등
        first = str(e).splitlines()[0]
        raise OpenModelError(DOWNLOAD_HELP.format(error=first)) from None


# ---- 캐시 파일(float16으로 줄여 저장)

def digest(model: OpenModel, chunks: list[str],
           questions: list[str]) -> str:
    """어떤 모델로 어떤 글을 임베딩했나(같으면 재생)."""
    body = json.dumps([model.name, model.revision, model.query_prefix,
                       model.doc_prefix, chunks, questions],
                      ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


def save_vectors(path: Path, texts_hash: str, v: OpenVectors) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"hash": texts_hash, "index_seconds": v.index_seconds,
            "device": v.device}
    np.savez_compressed(path, chunks=v.chunks.astype(np.float16),
                        queries=v.queries.astype(np.float16),
                        meta=json.dumps(meta))


def load_vectors(path: Path) -> tuple[str, OpenVectors]:
    data = np.load(path)
    meta = json.loads(str(data["meta"]))
    chunks = normalize(data["chunks"].astype(np.float32))
    queries = normalize(data["queries"].astype(np.float32))
    return meta["hash"], OpenVectors(chunks, queries,
                                     meta["index_seconds"], meta["device"])
