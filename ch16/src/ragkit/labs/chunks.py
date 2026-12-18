"""문서를 청크로 잘라 본다(2장, 키 필요 없음).

uv run python -m ragkit.labs.chunks          # reg-01(연차휴가 규정)
uv run python -m ragkit.labs.chunks faq-04   # 다른 문서
"""

import argparse
from pathlib import Path

from ragkit.labs.common import require_dir
from ragkit.pipeline import PipelineConfig, read_docs, split_chunks

POLICY_DIR = Path("data/policy")


def one_line(text: str) -> str:
    return " ".join(text.split())  # 줄바꿈을 한 칸으로


def main() -> None:
    parser = argparse.ArgumentParser(description="청크 보기")
    parser.add_argument("doc_id", nargs="?", default="reg-01")
    args = parser.parse_args()

    config = PipelineConfig()
    docs = read_docs(require_dir(POLICY_DIR))
    chunks = split_chunks(docs, config)
    print(f"[청크] 문서 {len(docs)}개 → 청크 {len(chunks)}개 "
          f"({config.chunk_size}자, 겹침 {config.chunk_overlap}자)")
    mine = [c for c in chunks if c.doc_id == args.doc_id]
    if not mine:
        raise SystemExit(f"없는 문서 id: {args.doc_id}")
    for n, c in enumerate(mine, 1):
        print(f"  {n}. {c.doc_id} {c.start}–{c.end} ({len(c.text)}자)")
        print(f"     시작: {one_line(c.text[:30])}…")
        print(f"     끝:   …{one_line(c.text[-30:])}")


if __name__ == "__main__":
    main()
