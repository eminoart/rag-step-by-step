"""에이전트(15장): 모델이 도구를 골라 부르며 검색을 되풀이한다.

루프를 직접 짠다(SDK의 자동 함수 호출은 끈다). 한 바퀴는
  모델 호출 → 함수 호출 요청 읽기 → 우리 코드가 도구 실행 → 결과를
  대화에 붙임 → 멈춤 판단
이다. 모델이 도구를 부르지 않고 답(③ 구조화 출력 JSON)을 내면 끝난다.
멈춤 조건(도구 호출·모델 호출·누적 입력·같은 검색어 되풀이)은
labs/ch15_rules.py에 결과 전에 고정한 값을 쓴다. 조건에 닿으면 도구를
끄고(mode NONE) 모은 근거로 마지막 답을 한 번 받는다.

도구가 돌려준 조각에는 대화 전체에서 이어지는 번호 [1], [2]…를 붙인다.
답의 citations는 이 번호다. 그래서 답 읽기·형식 검사·채점은 5장
answer_with_citations와 같은 코드(read_reply)를 쓴다.

응답 캐시: 대화 전체(contents)·도구 목록·마지막 답 여부·바퀴 번호가
키다. 도구 결과는 늘 같으므로 캐시만으로 같은 경로가 다시 나온다.
"""

import hashlib
import json
import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from google.genai import types

from ragkit.cache import _now, _open, _usage_row
from ragkit.cost import CostLog
from ragkit.generate import ANSWER_SCHEMA, Answer, read_reply
from ragkit.labs import ch15_rules as rules
from ragkit.llm import GeminiLLM, Usage
from ragkit.pipeline import SYSTEM, Hit

# SDK가 함수 호출 응답을 글로 읽을 때 내는 경고(여기서는 parts를 직접 읽음)
logging.getLogger("google_genai.types").setLevel(logging.ERROR)

DECLARATIONS = {
    rules.SEARCH: types.FunctionDeclaration(
        name=rules.SEARCH,
        description=("근로기준법·시행령·시행규칙에서 query와 뜻이 가까운 "
                     "조각 5개를 찾는다. 조각마다 [번호]·조문 id·글"),
        parameters_json_schema={
            "type": "object",
            "properties": {"query": {"type": "string",
                                     "description": "찾을 말"}},
            "required": ["query"],
        },
    ),
    rules.ARTICLE: types.FunctionDeclaration(
        name=rules.ARTICLE,
        description="조문 하나의 전문을 받는다",
        parameters_json_schema={
            "type": "object",
            "properties": {"id": {
                "type": "string",
                "description": "조문 id. 예: 법:60, 영:30, 규칙:9, "
                               "법:43의2"}},
            "required": ["id"],
        },
    ),
    rules.NEIGHBORS: types.FunctionDeclaration(
        name=rules.NEIGHBORS,
        description=("이 조문이 가리키거나 이 조문을 가리키는 조문 id와 "
                     "관계(참조·위임) 목록. 글은 주지 않는다"),
        parameters_json_schema={
            "type": "object",
            "properties": {"id": {"type": "string",
                                  "description": "조문 id"}},
            "required": ["id"],
        },
    ),
}

AGENT_RULES = """\
[할 일]
아래 질문에 근로기준법·시행령·시행규칙으로 답합니다. 법령은 도구로만
볼 수 있습니다. 한 조문이 다른 조문('제N조에 따른', '대통령령으로
정하는')을 가리키면 그 조문도 찾아봅니다. 근거가 모이면 도구를
부르지 말고 바로 답합니다. 도구 호출은 모두 {limit}번까지입니다.

[답 규칙]
1. 도구 결과로 받은 조각만 근거로 답합니다.
2. 답을 문장으로 나눠 sentences에 넣고, 문장마다 citations에 근거
   조각 번호([번호]의 숫자)를 넣습니다.
3. 받은 조각에서 답을 찾을 수 없으면 refused를 true로, sentences를
   빈 목록으로 둡니다."""

STOP_AGAIN = "같은 검색어를 또 써서 여기서 멈춥니다."
NOT_RUN = "도구 호출 상한이라 실행하지 않았습니다."


@dataclass
class Step:
    """실행 기록 한 줄: 몇 번째 모델 호출에서 무엇을 불렀고 무엇을 봤나."""

    call: int  # 모델 호출 번호(1부터)
    tool: str
    arg: str
    seen: list[str] = field(default_factory=list)  # 받은 조문 id
    note: str = ""  # 경고·상한·오류


@dataclass
class AgentResult:
    answer: Answer
    context: list[Hit]  # 본 조각(번호 차례). 인용 번호가 가리킴
    steps: list[Step]
    stop: str  # 멈춘 까닭(ch15_rules의 ANSWERED 등)
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0


@dataclass
class Reply:
    content: types.Content | None
    calls: list[types.FunctionCall]
    text: str
    usage: Usage


# ---- 모델 호출(캐시)

def tool_config(tools: tuple[str, ...], final: bool
                ) -> types.GenerateContentConfig:
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=[
            DECLARATIONS[t] for t in tools])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(
            disable=True),
        response_mime_type="application/json",
        response_json_schema=ANSWER_SCHEMA,
    )
    if final:  # 마지막 답: 도구를 부를 수 없게
        config.tool_config = types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(
                mode="NONE"))
    return config


def dump(content: types.Content) -> dict:
    return content.model_dump(mode="json", exclude_none=True)


class AgentModel:
    """도구를 단 생성 모델. 같은 대화면 저장한 응답을 돌려준다."""

    def __init__(self, path: Path, costs: CostLog, client=None):
        self.path = path
        self.costs = costs
        self.model = rules.MODEL
        self._client = client
        self.records: dict[str, dict] = {}
        if path.exists():
            with _open(path, "r") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.records[row["key"]] = row

    @property
    def client(self):
        if self._client is None:  # 처음 API를 부를 때 키를 읽는다
            self._client = GeminiLLM().client
        return self._client

    def step(self, contents: list[types.Content], tools: tuple[str, ...],
             *, final: bool, run: int, attempt: int = 0) -> Reply:
        request = {"kind": "agent", "model": self.model,
                   "system": SYSTEM, "tools": list(tools),
                   "final": final, "run": run, "attempt": attempt,
                   "contents": [dump(c) for c in contents]}
        text = json.dumps(request, ensure_ascii=False, sort_keys=True)
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        start = time.perf_counter()
        record = self.records.get(key)
        cached = record is not None
        if not cached:
            record = self._call(key, contents, tools, final)
        usage = Usage(**record["usage"])
        self.costs.add("generate", self.model, usage, cached=cached,
                       seconds=time.perf_counter() - start)
        return read_record(record)

    def _call(self, key, contents, tools, final) -> dict:
        response = self.client.models.generate_content(
            model=self.model, contents=contents,
            config=tool_config(tools, final))
        meta = response.usage_metadata
        candidate = response.candidates[0] if response.candidates else None
        content = candidate.content if candidate else None
        usage = Usage(
            meta.prompt_token_count if meta else None,
            ((meta.candidates_token_count or 0)
             + (meta.thoughts_token_count or 0)) if meta else None,
            meta.cached_content_token_count if meta else None)
        record = {
            "key": key, "kind": "agent", "model": self.model,
            "output": dump(content) if content else None,
            "usage": _usage_row(usage),
            "finish_reason": (str(candidate.finish_reason.value)
                              if candidate and candidate.finish_reason
                              else None),
            "created_at": _now(),
        }
        self._save(record)  # 형식이 깨진 응답도 남긴다(같은 경로 재생)
        return record

    def _save(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with _open(self.path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.records[record["key"]] = record


def read_record(record: dict) -> Reply:
    usage = Usage(**record["usage"])
    if not record["output"]:
        return Reply(None, [], "", usage)
    content = types.Content.model_validate(record["output"])
    parts = content.parts or []
    calls = [p.function_call for p in parts if p.function_call]
    text = "".join(p.text for p in parts if p.text and not p.thought)
    return Reply(content, calls, text, usage)


# ---- 도구

class Toolbox:
    """도구 실행. 받은 조각에 대화 전체에서 이어지는 번호를 붙인다."""

    def __init__(self, search, articles: dict[str, Hit], graph,
                 titles: dict[str, str]):
        self.search = search  # query → 조각(Hit) K개
        self.articles = articles  # 조문 id → 조문 전문(Hit)
        self.graph = graph  # 14장 규칙 그래프
        self.titles = titles
        self.context: list[Hit] = []
        self.numbers: dict[tuple, int] = {}

    def number(self, hit: Hit) -> tuple[int, bool]:
        """(번호, 처음 본 조각인가)."""
        c = hit.chunk
        key = (c.doc_id, c.start, c.end)
        if key in self.numbers:
            return self.numbers[key], False
        self.context.append(hit)
        self.numbers[key] = len(self.context)
        return len(self.context), True

    def show(self, hits: list[Hit]) -> str:
        blocks = []
        for hit in hits:
            n, new = self.number(hit)
            doc = hit.chunk.doc_id
            if new:
                blocks.append(f"[{n}] {doc} {self.titles[doc]}\n"
                              f"{hit.chunk.text}")
            else:
                blocks.append(f"[{n}] {doc} (앞에서 이미 받음)")
        return "\n\n".join(blocks)

    def run_search(self, query: str) -> tuple[str, list[str]]:
        hits = self.search(query)
        return self.show(hits), [h.chunk.doc_id for h in hits]

    def run_article(self, article: str) -> tuple[str, list[str]]:
        hit = self.articles.get(article.strip())
        if hit is None:
            return ("없는 조문 id입니다. '법:60', '영:30'처럼 "
                    "씁니다.", [])
        return self.show([hit]), [hit.chunk.doc_id]

    def run_neighbors(self, article: str) -> str:
        node = article.strip()
        if node not in self.graph:
            return "없는 조문 id입니다. '법:60', '영:30'처럼 씁니다."
        lines = []  # 'A → B (참조)' = A가 B를 가리킴
        for _, other, data in self.graph.out_edges(node, data=True):
            lines += [f"{node} → {other} ({k})" for k in data["kinds"]
                      if k in rules.NEIGHBOR_EDGES]
        for other, _, data in self.graph.in_edges(node, data=True):
            lines += [f"{other} → {node} ({k})" for k in data["kinds"]
                      if k in rules.NEIGHBOR_EDGES]
        return "\n".join(lines) or "참조·위임으로 이어진 조문이 없습니다."


# ---- 루프

def first_message(question: str, tools: tuple[str, ...]
                  ) -> types.Content:
    text = (AGENT_RULES.format(limit=rules.MAX_TOOL_CALLS)
            + f"\n\n[질문]\n{question}")
    return types.Content(role="user", parts=[types.Part(text=text)])


@dataclass
class Loop:
    """한 문항을 도는 동안 세는 것."""

    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    queries: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)

    def stop(self) -> str | None:
        return rules.stop_reason(self.tool_calls, self.model_calls,
                                 self.input_tokens,
                                 rules.repeat_count(self.queries))


def run_tool(box: Toolbox, loop: Loop, call: types.FunctionCall
             ) -> tuple[str, Step]:
    """도구 하나 실행 → (관찰 글, 실행 기록)."""
    args = call.args or {}
    arg = str(args.get("query") or args.get("id") or "")
    step = Step(loop.model_calls, call.name, arg)
    if call.name == rules.SEARCH:
        before = rules.repeat_count(loop.queries)
        loop.queries.append(arg)
        repeats = rules.repeat_count(loop.queries)
        if repeats > before:  # 되풀이: 검색하지 않는다
            step.note = "되풀이 경고" if repeats == 1 else "되풀이 멈춤"
            text = rules.REPEAT_WARNING if repeats == 1 else STOP_AGAIN
            return text, step
        text, step.seen = box.run_search(arg)
    elif call.name == rules.ARTICLE:
        text, step.seen = box.run_article(arg)
    elif call.name == rules.NEIGHBORS and box.graph is not None:
        text = box.run_neighbors(arg)
        step.note = "이웃 목록"
    else:
        text, step.note = f"없는 도구입니다: {call.name}", "없는 도구"
    return text, step


def tool_round(box: Toolbox, loop: Loop, calls, span) -> types.Content:
    """이번 응답의 함수 호출을 실행해 대화에 붙일 응답 하나로 묶는다."""
    allowed = rules.tools_to_run(loop.tool_calls, len(calls))
    parts = []
    for i, call in enumerate(calls):
        if i < allowed:
            with span(f"tool:{call.name}"):
                text, step = run_tool(box, loop, call)
            loop.tool_calls += 1
        else:
            text = NOT_RUN
            step = Step(loop.model_calls, call.name, "", note="상한")
        loop.steps.append(step)
        parts.append(types.Part.from_function_response(
            name=call.name, response={"result": text}, id=call.id))
    return types.Content(role="user", parts=parts)


def call_model(model: AgentModel, loop: Loop, contents, tools, span,
               *, final: bool, run: int, attempt: int = 0) -> Reply:
    with span("model"):
        reply = model.step(contents, tools, final=final, run=run,
                           attempt=attempt)
    loop.model_calls += 1
    loop.input_tokens += reply.usage.input_tokens or 0
    return reply


def run_agent(model: AgentModel, box: Toolbox, question: str,
              tools: tuple[str, ...], run: int = 0, span=None
              ) -> AgentResult:
    """질문 하나를 에이전트로. span(name)은 지연 재기용(없으면 그냥)."""
    span = span or (lambda name: nullcontext())
    loop = Loop()
    contents = [first_message(question, tools)]
    reply, stop = None, None
    while True:
        stop = loop.stop()
        if stop:
            break
        reply = call_model(model, loop, contents, tools, span,
                           final=False, run=run)
        if not reply.calls:
            stop = rules.ANSWERED
            break
        contents = contents + [reply.content]
        contents = contents + [tool_round(box, loop, reply.calls, span)]
    if stop != rules.ANSWERED:  # 상한: 도구를 끄고 마지막 답을 받는다
        reply = call_model(model, loop, contents, tools, span,
                           final=True, run=run)
    answer = read_answer(model, loop, contents, tools, span, reply, run,
                         box.context)
    return AgentResult(answer, box.context, loop.steps, stop,
                       loop.model_calls, loop.tool_calls,
                       loop.input_tokens)


def read_answer(model, loop, contents, tools, span, reply, run,
                context) -> Answer:
    """답 JSON을 읽고 검사한다. 걸리면 호출이 남았을 때만 한 번 더."""
    raw, first = reply.text, ""
    sentences, refused, problems = read_reply("json", raw, context)
    if problems and loop.model_calls < rules.MAX_MODEL_CALLS:
        first = raw
        reply = call_model(model, loop, contents, tools, span,
                           final=True, run=run, attempt=1)
        raw = reply.text
        sentences, refused, problems = read_reply("json", raw, context)
    retries = int(bool(first))
    if problems:
        return Answer((), True, "check", tuple(problems), retries, raw,
                      first)
    stage = "llm" if refused else None
    return Answer(tuple(sentences), refused, stage, (), retries, raw,
                  first)
