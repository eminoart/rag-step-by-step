"""4부 법령을 조문 단위로 자르고 크기를 잰다(14장).

uv run python -m ragkit.labs.law_chunks

법령마다 조문 수·청크 수·글자 수·토큰 수를 찍는다. 토큰은 Gemini
count_tokens(무료, 답을 만들지 않음)로 센 값을 cache/ch14-tokens.json에
남겨 두고 다시 쓴다. 그래서 키 없이도 같은 숫자가 나온다. '묶음 전체'는
세 법령 조문을 모두 이어 붙인 글로, 15장 긴 문맥 칸이 한 번에 넣는 크기다.
"""

import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from ragkit.config import ANSWER_MODEL, CACHE_DIR, has_api_key
from ragkit.labs.common import friendly_errors
from ragkit.law import (
    CHUNK_MAX, FILES, LAW_DIR, deleted_articles, read_laws,
    split_articles,
)
from ragkit.llm import GeminiLLM

TOKEN_CACHE = CACHE_DIR / "ch14-tokens.json"
SAMPLE = "법:60"  # 청크 보기로 찍을 조문(연차 유급휴가, 1부 사내 규정)


class TokenCounter:
    """'모델:글의 sha256' → 토큰 수. 없을 때만 API를 부른다.
    토크나이저는 답변 모델 것(15장 긴 문맥 칸이 이 모델에 넣는다)."""

    def __init__(self, path: Path = TOKEN_CACHE):
        self.path = path
        self.saved = json.loads(path.read_text("utf-8")) \
            if path.exists() else {}
        self.llm = None
        self.calls = 0

    def count(self, text: str) -> int | None:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = f"{ANSWER_MODEL}:{digest}"
        if key not in self.saved:
            if not has_api_key():
                return None
            self.llm = self.llm or GeminiLLM(ANSWER_MODEL)
            with friendly_errors():
                self.saved[key] = self.llm.count_tokens(text)
            self.calls += 1
            self.path.write_text(json.dumps(self.saved, indent=1) + "\n")
        return self.saved[key]


def tokens_text(n: int | None) -> str:
    return "키 없음" if n is None else f"{n:,}"


def article_text(docs) -> str:
    """조문을 '머리 줄 + 본문'으로 이어 붙인 글(긴 문맥 칸이 넣는 글)."""
    return "\n\n".join(f"{d.title}\n{d.text}" for d in docs)


def main() -> None:
    laws, docs = read_laws()
    chunks = split_articles(docs)
    gone = deleted_articles()
    counter = TokenCounter()
    print(f"[원문] {LAW_DIR}/ 세 파일, 본칙만(부칙·별지 서식 뺌)")
    print("| 법령 | 시행일 | 조문 | 삭제 조문 뺌 | 청크 | 글자 | 토큰 |")
    print("|---|---|---|---|---|---|---|")
    for law in laws:
        mine = [d for d in docs if d.meta["prefix"] == law.prefix]
        parts = [c for c in chunks if c.meta["prefix"] == law.prefix]
        text = article_text(mine)
        removed = sum(g.startswith(law.prefix + ":") for g in gone)
        print(f"| {law.title} | {law.effective} | {len(mine)} | "
              f"{removed} | {len(parts)} | {len(text):,} | "
              f"{tokens_text(counter.count(text))} |")
    whole = article_text(docs)
    print(f"| 묶음 전체 | - | {len(docs)} | {len(gone)} | {len(chunks)} "
          f"| {len(whole):,} | {tokens_text(counter.count(whole))} |")
    print_chunk_sizes(chunks, counter)
    print_attachments(laws)
    print_sample(chunks)
    print(f"[토큰] {ANSWER_MODEL} 기준, {TOKEN_CACHE}에서 읽음, "
          f"count_tokens 새 호출 {counter.calls}회(무료)")


def print_chunk_sizes(chunks, counter: TokenCounter) -> None:
    sizes = [len(c.text) for c in chunks]
    per_doc = Counter(c.doc_id for c in chunks)
    split = sum(n > 1 for n in per_doc.values())
    every = counter.count("\n\n".join(c.text for c in chunks))
    print(f"[청크] {len(chunks)}개: 조문 하나가 청크 하나, {CHUNK_MAX}자"
          f"를 넘는 조문 {split}개만 항 단위로 나눔")
    print(f"  글자 수 최소 {min(sizes)} · 중앙값 "
          f"{statistics.median(sizes):.0f} · 최대 {max(sizes)}")
    print(f"  청크 글을 모두 더하면 토큰 {tokens_text(every)}"
          "(머리 줄이 청크마다 반복돼 묶음 전체보다 많다)")


def print_attachments(laws) -> None:
    kinds = {}
    for law in laws:
        for kind, n in law.attachments.items():
            kinds[kind] = kinds.get(kind, 0) + n
    listed = ", ".join(f"{k} {v}개" for k, v in kinds.items())
    print(f"[뺀 것] 첨부 {listed}: 사본에는 제목과 파일 링크(HWP·PDF)"
          "뿐이라 본문에 넣지 않음. 부칙도 뺌")


def print_sample(chunks) -> None:
    mine = [c for c in chunks if c.doc_id == SAMPLE]
    print(f"[보기] {SAMPLE} → 청크 {len(mine)}개")
    for c in mine:
        first = c.text.splitlines()
        print(f"  ({c.meta['paragraphs'] or '전체'}, {len(c.text)}자) "
              f"{first[0]} / {first[1][:30]}…")
    meta = {k: mine[0].meta[k] for k in
            ("law", "article", "effective", "paragraphs")}
    print(f"  메타데이터: {meta}")


if __name__ == "__main__":
    main()
