"""검색 색인 저장(2장): 벡터는 .npy, 청크 정보는 .jsonl.

12장에서 ragkit/index.py를 ragkit/index/saved.py로 옮겼다(인덱스 패키지).

.jsonl 첫 줄은 메타데이터(모델·차원·접두어·청크 설정)다.
임베딩 모델이나 차원이 바뀌면 색인 전체를 다시 만들어야 하므로
무엇으로 만든 색인인지 꼭 같이 남긴다(3장에서 numpy로 읽는다).
응답 캐시(cache/)와는 따로 둔다.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from ragkit.llm import LLM
from ragkit.pipeline import Chunk, PipelineConfig


def index_meta(llm: LLM, config: PipelineConfig) -> dict:
    return {
        "model": llm.embed_model,
        "dim": llm.embed_dim,
        "prefix": {  # 빈 글에 붙는 접두어 = 접두어 자체
            "document": llm.embed_text("", "document"),
            "query": llm.embed_text("", "query"),
        },
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
    }


def save_index(
    path: Path, vectors: np.ndarray, chunks: list[Chunk], meta: dict
) -> None:
    """path가 index/ch02-v0이면 ch02-v0.npy와 ch02-v0.jsonl을 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), vectors)
    with path.with_suffix(".jsonl").open("w", encoding="utf-8") as f:
        head = meta | {"chunks": len(chunks)}
        f.write(json.dumps(head, ensure_ascii=False) + "\n")
        for chunk in chunks:
            f.write(json.dumps(asdict(chunk), ensure_ascii=False) + "\n")


def load_index(path: Path) -> tuple[np.ndarray, list[Chunk], dict]:
    vectors = np.load(path.with_suffix(".npy"))
    lines = path.with_suffix(".jsonl").read_text("utf-8").splitlines()
    meta = json.loads(lines[0])
    chunks = [Chunk(**json.loads(line)) for line in lines[1:]]
    return vectors, chunks, meta
