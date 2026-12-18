"""표를 그림으로 Gemini에게 읽히기(7장 그림 경로, 한 칸 비교).

PDF 쪽을 PNG로 바꿔(pypdfium2, 150dpi) 보낸다. PDF를 그대로 보내면
Gemini가 내장 글자도 함께 읽어 '그림만 보고 읽기'가 아니게 된다.
받은 Markdown 표는 색인 때 한 번만 만들어 글 경로와 같은 청크·검색에
넣는다(질문마다 그림을 보내지 않는다).
캐시 키는 PDF 파일 해시·쪽·dpi·모델·프롬프트(그림 바이트는 그리는
프로그램 판에 따라 달라질 수 있어 키에 넣지 않는다).
"""

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import pypdfium2 as pdfium
from google.genai import types

from ragkit.cache import request_key
from ragkit.cost import CostLog
from ragkit.llm import GeminiLLM, Usage, _finish_reason, _output_tokens

DPI = 150
PROMPT = """\
이 그림은 문서 한 쪽입니다. 그림에 있는 표만 Markdown 표로 옮기세요.
- 표마다 맨 위에 표 제목 줄(예: 표 1. …)을 그대로 쓰고, 그 아래 표를 씁니다.
- 머리 행을 넣고, 합쳐진 칸은 그 칸에 해당하는 모든 행에 같은 값을 씁니다.
- 빈 칸은 비워 둡니다. 표 밖의 글은 쓰지 않습니다."""


def page_png(path: Path, page: int, dpi: int = DPI) -> bytes:
    """PDF 한 쪽(1부터)을 PNG 바이트로."""
    pdf = pdfium.PdfDocument(path)
    try:
        image = pdf[page - 1].render(scale=dpi / 72).to_pil()
    finally:
        pdf.close()
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@dataclass(frozen=True)
class Transcript:
    text: str  # Markdown 표
    usage: Usage
    seconds: float  # API가 걸린 시간(캐시에 남긴 첫 호출의 값)
    cached: bool


class TableReader:
    """쪽 그림 → Markdown 표. 같은 요청은 cache/<이름>.jsonl에서."""

    def __init__(self, llm: GeminiLLM, path: Path, costs: CostLog):
        self.llm = llm
        self.path = path
        self.costs = costs
        self.records = {}
        if path.exists():
            for line in path.read_text("utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.records[record["key"]] = record

    def key(self, pdf: Path, page: int) -> str:
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        return request_key({
            "kind": "vision", "model": self.llm.model,
            "config": self.llm.gen_config, "prompt": PROMPT,
            "pdf": digest, "page": page, "dpi": DPI})

    def read(self, pdf: Path, page: int) -> Transcript:
        key = self.key(pdf, page)
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            record = self._call(key, pdf, page)
        usage = Usage(**record["usage"])
        self.costs.add("generate", self.llm.model, usage, cached=cached,
                       seconds=0.0 if cached else record["seconds"])
        return Transcript(record["output"], usage, record["seconds"],
                          cached)

    def _call(self, key: str, pdf: Path, page: int) -> dict:
        png = page_png(pdf, page)
        part = types.Part.from_bytes(data=png, mime_type="image/png")
        config = types.GenerateContentConfig(**self.llm.gen_config)
        start = time.perf_counter()
        response = self.llm.client.models.generate_content(
            model=self.llm.model, contents=[part, PROMPT], config=config)
        seconds = time.perf_counter() - start
        meta = response.usage_metadata
        record = {
            "key": key, "kind": "vision", "model": self.llm.model,
            "input": f"{pdf.name} {page}쪽 {DPI}dpi",
            "output": response.text or "",
            "usage": {"input_tokens": meta.prompt_token_count if meta
                      else None, "output_tokens": _output_tokens(meta)},
            "finish_reason": _finish_reason(response),
            "model_version": response.model_version,
            "seconds": round(seconds, 2),
            "png_sha256": hashlib.sha256(png).hexdigest()[:16],
            "created_at": datetime.now(timezone.utc).isoformat(
                timespec="seconds"),
        }
        if record["output"].strip() and record["finish_reason"] == "STOP":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.records[key] = record
        return record
