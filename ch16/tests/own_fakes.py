"""16장 끝 '내 문서로 보고서' 테스트·데모가 쓰는 가짜(키 없이, 0원).

- QuoteSynth: 합성 프롬프트의 [문서]에서 문장 하나를 인용하고, 그 문장
  앞 두 낱말로 질문을 만든다(4장 make_evalset의 합성 모델 자리).
- BigramEmbed: 글자 2-gram을 256칸에 세는 가짜 임베딩. 글자가 겹칠수록
  가깝다. 점수에는 뜻이 없다(흐름이 끝까지 도는지만 본다).
"""

import csv
import json
import re
import zlib
from pathlib import Path

from ragkit.llm import Embeddings, Generation, Usage, add_task_prefix

DOCS = Path(__file__).parent / "fixtures" / "own-docs"
ASK = [
    "{a} {b} 관련해서 정해진 게 있나요?",
    "{a} {b} 쪽은 어떻게 처리하면 되죠?",
    "{a} {b} 규칙이 궁금합니다",
    "혹시 {a} {b} 기준을 알 수 있을까요?",
]
NO_ANSWER = [
    "사내 동호회 지원금은 한 달에 얼마인가요?",
    "주차권은 어디서 신청하나요?",
    "구내식당 저녁은 몇 시까지 하나요?",
    "명함은 몇 장까지 새로 찍을 수 있나요?",
    "출장비 정산은 며칠 안에 하나요?",
]


class BigramEmbed:
    """LLM 인터페이스의 임베딩 쪽만 흉내 낸다(gemini-embedding-2 자리)."""

    model = "gemini-3.8-flash"
    embed_model = "gemini-embedding-2"
    embed_dim = 256

    def __init__(self, gen_config=None):
        self.gen_config = gen_config or {}
        self.embed_calls = 0

    def embed_text(self, text, task):
        return add_task_prefix(text, task)

    def embed(self, texts, *, task="document"):
        self.embed_calls += 1
        return Embeddings([self.vector(t) for t in texts],
                          self.embed_model, Usage(5 * len(texts)))

    def vector(self, text: str) -> list[float]:
        flat = re.sub(r"[\W_]", "", text)
        v = [0.0] * self.embed_dim
        v[0] = 0.1  # 빈 글도 길이 0이 되지 않게
        for i in range(len(flat) - 1):
            v[zlib.crc32(flat[i:i + 2].encode()) % self.embed_dim] += 1
        return v

    def generate(self, prompt, *, system=None):
        raise AssertionError("own_report는 답을 생성하지 않는다")


class QuoteSynth(BigramEmbed):
    """합성 모델 자리: JSON 하나를 돌려준다."""

    def __init__(self):
        super().__init__({"response_mime_type": "application/json"})
        self.generate_calls = 0

    def generate(self, prompt, *, system=None):
        self.generate_calls += 1
        n = self.generate_calls
        row = {"question": NO_ANSWER[n % len(NO_ANSWER)],
               "answer": "문서에 없음.", "quotes": []}
        if "[유형] 답 없음" not in prompt:
            doc_id, passage = re.search(
                r"\[문서 doc_id=(\S+)\] .*\n([\s\S]+?)\n\[규칙\]",
                prompt).groups()
            lines = [ln for ln in passage.splitlines()
                     if len(ln.split()) >= 3 and not ln.startswith("#")]
            line = lines[n % len(lines)]
            a, b = line.split()[:2]
            row["question"] = ASK[n % len(ASK)].format(a=a, b=b)
            row["answer"] = line
            row["quotes"] = [{"doc_id": doc_id, "quote": line}]
        text = json.dumps(row, ensure_ascii=False)
        return Generation(text, self.model, Usage(100, 50), "STOP", "fake")


def fill_review(path: Path, drop: int = 1) -> None:
    """검토 시트에 판정을 적는다: 앞 drop개는 버림, 나머지는 유지."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for n, row in enumerate(rows):
        row["판정"] = "버림" if n < drop else "유지"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
