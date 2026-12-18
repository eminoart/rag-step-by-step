"""오픈 모델 bge-m3로 같은 검색을 한 번 돌려 본다(3장, 선택 절).

uv sync --group open
uv run python -m ragkit.labs.bge_m3

처음 실행하면 모델(약 2.3GB)을 Hugging Face에서 내려받는다. CPU로 돈다.
키는 필요 없다(Gemini 쪽은 2장 캐시에서 재생).
bge-m3는 질의에 지시문·접두어를 붙이지 않는다(모델 카드).
점수 비교는 11장에서 한다. 여기서는 상위 5개만 나란히 본다.
"""

import os
import sys
import time

import numpy as np

from ragkit.labs.baseline import load_questions
from ragkit.labs.common import cached_gemini, friendly_errors, print_cost
from ragkit.labs.rag import CACHE_NAME
from ragkit.labs.yardstick import (
    doc_matrix, load_chunks, print_row, query_matrix, rank,
)
from ragkit.search import normalize

MODEL = "BAAI/bge-m3"
REVISION = "5617a9f61b028005a4858fdac845db406aefb181"  # 모델 버전 고정
INSTALL_HELP = """\
sentence-transformers가 설치되어 있지 않습니다.
  uv sync --group open
으로 설치한 뒤 다시 실행하세요(torch CPU판, 약 1.2GB)."""
DOWNLOAD_HELP = """모델을 불러오지 못했습니다: {error}
  처음 실행할 때 huggingface.co에서 약 2.2GB를 내려받습니다.
  회사망에서 막히면 0장의 '회사 PC에서 설치가 막힐 때'를 보거나
  코랩에서 실행하세요. 이 절은 건너뛰어도 3장을 끝낼 수 있습니다."""


def load_model():
    # 이 버전에는 pytorch_model.bin만 있다. transformers가 safetensors
    # 변환본(약 2.3GB)을 뒤에서 하나 더 내려받지 않게 막는다
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        sys.exit(INSTALL_HELP)
    try:
        return SentenceTransformer(MODEL, revision=REVISION, device="cpu")
    except OSError as e:  # 접속 실패·디스크 부족 등
        sys.exit(DOWNLOAD_HELP.format(error=str(e).splitlines()[0]))


def first_hit(question: dict, best, chunks) -> str:
    """정답 문서가 처음 나온 순위(없으면 -)."""
    for n, i in enumerate(best, 1):
        if chunks[i].doc_id in question["docs"]:
            return str(n)
    return "-"


def main() -> None:
    gemini = cached_gemini(CACHE_NAME)
    chunks = load_chunks()
    questions = load_questions()
    with friendly_errors():
        base = rank(query_matrix(gemini, questions),
                    doc_matrix(gemini, chunks))

    start = time.perf_counter()
    model = load_model()
    print(f"[bge-m3] 불러오기 {time.perf_counter() - start:.1f}초")
    start = time.perf_counter()
    docs = model.encode([c.text for c in chunks], batch_size=8)
    queries = model.encode([q["question"] for q in questions])
    print(f"[bge-m3] 청크 {len(docs)}개 + 질문 {len(queries)}개 임베딩 "
          f"{time.perf_counter() - start:.1f}초, {docs.shape[1]}차원")
    lengths = np.linalg.norm(docs, axis=1)
    print(f"[bge-m3] 길이 {lengths.min():.6f}~{lengths.max():.6f}")

    open_rank = rank(normalize(queries), normalize(docs))
    print("[상위 5개] 겹침 기준 = Gemini(2장)")
    print_row("gemini-embedding-2", questions, base, base, chunks)
    print_row("bge-m3", questions, open_rank, base, chunks)
    print("[문항별] 정답 문서 첫 순위 Gemini / bge-m3, 겹친 청크")
    for q, a, b in zip(questions, base, open_rank):
        same = len(set(a) & set(b))
        print(f"  {q['id']} {first_hit(q, a, chunks):>2} / "
              f"{first_hit(q, b, chunks):<2} 겹침 {same}  {q['question']}")
    print_cost(gemini)


if __name__ == "__main__":
    main()
