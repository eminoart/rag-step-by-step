"""LLM 채점기(6장): 정답성·충실도·인용을 채점 모델에게 묻는다.

채점 모델은 답변 모델과 다르다(config.JUDGE_MODEL). 물음은 셋이다.
  정답성  기대 답과 견줘 맞음/틀림(부분 정답은 틀림)
  충실도  답을 주장으로 쪼갬 → 주장마다 인용 청크에 있나
  인용    문장마다 그 문장이 단 번호의 청크에 있나
채점 이유를 먼저 쓰게 하고(reason), 이유도 함께 저장한다.
채점 프롬프트가 바뀌면 점수를 비교할 수 없으니 버전과 해시를 남긴다.
보정(calibrate)은 판정 예시를 프롬프트에 붙인 새 버전이다.
두 번째 채점자(GPT, 결정 14)는 같은 Judge에 공급자만 바꿔 끼운다
(GptLLM). 기준표·틀·입력·JSON 모양이 Gemini 채점기와 같다.
"""

import json
from dataclasses import dataclass
from importlib.resources import files

from ragkit.cache import CachedLLM
from ragkit.config import GPT_JUDGE_MODEL, read_openai_key
from ragkit.eval.evalset import EvalItem, sha256
from ragkit.llm import Generation, Usage

VERSION = "judge-v1"
MAX_ATTEMPTS = 2  # JSON이 깨지면 한 번 더 묻는다
CORRECT, WRONG = "맞음", "틀림"

SYSTEM = (
    "당신은 사내 규정 챗봇의 답을 채점하는 채점자입니다. "
    "주어진 글만 보고 판단하고, 요청한 JSON만 씁니다."
)

# 사람 라벨 시트에도 같은 네 줄을 싣는다(labs.label_sheet)
RUBRIC = (
    "정답성: 기대 답의 결론·숫자·조건을 모두 담으면 맞음, 하나라도 "
    "빠지거나 다르면 틀림(부분 정답은 틀림)",
    "개정 충돌 문항은 개정 뒤 규정이 기준이다. 옛 규정을 지금 "
    "규정처럼 말하면 틀림",
    "충실도: 주장마다 인용 청크 글에 있는지 본다. 청크에 없으면 "
    "맞는 상식이어도 뒷받침이 아니다",
    "답의 길이·말투·자신감은 점수에 넣지 않는다",
)

CORRECT_TEMPLATE = """\
[질문]
{question}

[기대 답]
{expected}

[챗봇 답]
{answer}
{note}
[채점 기준]
{rubric}
{examples}
reason에 판단 근거를 한두 문장으로 먼저 쓰고, verdict에 "맞음" 또는
"틀림"을 씁니다. 형식: {{"reason": "…", "verdict": "맞음"}}"""

REVISED_NOTE = "\n[문항 종류] 개정 충돌: 규정이 바뀐 문항입니다.\n"

CLAIMS_TEMPLATE = """\
[질문]
{question}

[챗봇 답]
{answer}

챗봇 답을 더 쪼갤 수 없는 주장으로 나눕니다. 주장마다 혼자 읽어도
뜻이 통하게 씁니다(질문의 주어를 넣고 '그것' 같은 말을 풉니다).
인용 번호 [1]은 지웁니다. 형식: {{"claims": ["…", "…"]}}"""

SUPPORT_TEMPLATE = """\
[근거 조각]
{chunks}

[주장]
{claims}

주장마다 근거 조각만으로 뒷받침되는지 판단합니다. 조각에 없는
내용, 조각과 다른 숫자, 조각에서 이끌어 낼 수 없는 결론은 뒷받침이
아닙니다. 맞는 상식이어도 조각에 없으면 뒷받침이 아닙니다.
{examples}
주장 번호마다 reason을 먼저 쓰고 supported에 true/false를 씁니다.
형식: {{"checks": [{{"n": 1, "reason": "…", "supported": true}}]}}"""

CITE_TEMPLATE = """\
[문장과 그 문장이 인용한 조각]
{pairs}

문장마다 인용한 조각에 그 문장의 내용이 있는지 판단합니다. 다른
조각에만 있으면 false입니다.
문장 번호마다 reason을 먼저 쓰고 supported에 true/false를 씁니다.
형식: {{"checks": [{{"n": 1, "reason": "…", "supported": true}}]}}"""


@dataclass(frozen=True)
class Verdict:
    label: str  # "맞음"·"틀림", 채점이 실패하면 ""
    reason: str


@dataclass(frozen=True)
class Check:
    text: str  # 주장 또는 문장
    supported: bool
    reason: str


@dataclass(frozen=True)
class Example:
    """보정용 판정 예시 하나(보정용 10건에서 고른다)."""

    question: str
    expected: str
    answer: str
    label: str  # 정답성 라벨, 또는 충실도 라벨
    reason: str
    id: str = ""  # 어느 문항인지(출력용, 프롬프트에는 넣지 않음)


def numbered(lines: list[str]) -> str:
    return "\n".join(f"{n}. {line}" for n, line in enumerate(lines, 1))


def ruling(e: Example) -> str:
    """예시의 판정 줄. 이유가 비었으면(사람이 안 적음) 판정만."""
    return f"판정: {e.label}" + (f" (이유: {e.reason})" if e.reason else "")


def correct_block(examples: tuple[Example, ...]) -> str:
    if not examples:
        return ""
    parts = ["\n[채점 예시]"]
    for e in examples:
        parts += [f"질문: {e.question}", f"기대 답: {e.expected}",
                  f"챗봇 답: {e.answer}", ruling(e), ""]
    return "\n".join(parts)


def support_block(examples: tuple[Example, ...]) -> str:
    if not examples:
        return ""
    parts = ["\n[채점 예시: 답 전체의 충실도]"]
    for e in examples:
        parts += [f"챗봇 답: {e.answer}", ruling(e), ""]
    return "\n".join(parts)


class Judge:
    """채점 모델을 감싼다. 같은 요청은 캐시에서 꺼낸다."""

    def __init__(
        self, llm: CachedLLM, version: str = VERSION,
        correct_examples: tuple[Example, ...] = (),
        faith_examples: tuple[Example, ...] = (),
    ):
        self.llm = llm
        self.version = version
        self.correct_examples = correct_examples
        self.faith_examples = faith_examples
        self.failures = 0  # 두 번 물어도 JSON을 못 읽은 수

    def prompt_hash(self) -> str:
        """틀·기준·예시가 한 글자만 바뀌어도 해시가 바뀐다."""
        parts = [SYSTEM, *RUBRIC, CORRECT_TEMPLATE, REVISED_NOTE,
                 CLAIMS_TEMPLATE, SUPPORT_TEMPLATE, CITE_TEMPLATE,
                 correct_block(self.correct_examples),
                 support_block(self.faith_examples),
                 json.dumps(self.llm.gen_config, sort_keys=True)]
        return sha256("\n".join(parts))[:12]

    def correctness(self, item: EvalItem, answer: str) -> Verdict:
        note = REVISED_NOTE if item.tags["type"] == "개정 충돌" else ""
        prompt = CORRECT_TEMPLATE.format(
            question=item.question, expected=item.answer, answer=answer,
            note=note, rubric=numbered(list(RUBRIC[:2] + RUBRIC[3:])),
            examples=correct_block(self.correct_examples))
        data = self.ask(prompt, lambda d: d["verdict"] in (CORRECT, WRONG))
        if data is None:
            return Verdict("", "채점 실패")
        return Verdict(data["verdict"], str(data.get("reason", "")))

    def claims(self, question: str, answer: str) -> list[str]:
        prompt = CLAIMS_TEMPLATE.format(question=question, answer=answer)
        data = self.ask(prompt, lambda d: isinstance(d["claims"], list))
        if data is None:
            return []
        return [str(c).strip() for c in data["claims"] if str(c).strip()]

    def support(self, claims: list[str], chunks: list[str]) -> list[Check]:
        """주장마다 근거 조각(인용 청크)에 있나."""
        if not claims:
            return []
        prompt = SUPPORT_TEMPLATE.format(
            chunks="\n\n".join(chunks), claims=numbered(claims),
            examples=support_block(self.faith_examples))
        return self.checks(prompt, claims)

    def faithfulness(
        self, question: str, answer: str, chunks: list[str]
    ) -> list[Check]:
        """충실도 두 단계: 주장으로 쪼개기 → 주장마다 대조."""
        return self.support(self.claims(question, answer), chunks)

    def citations(self, pairs: list[tuple[str, str]]) -> list[Check]:
        """(문장, 그 문장이 인용한 조각 글) 목록을 문장마다 대조."""
        if not pairs:
            return []
        lines = [f"[문장 {n}] {s}\n인용한 조각:\n{c}"
                 for n, (s, c) in enumerate(pairs, 1)]
        prompt = CITE_TEMPLATE.format(pairs="\n\n".join(lines))
        return self.checks(prompt, [s for s, _ in pairs])

    def checks(self, prompt: str, texts: list[str]) -> list[Check]:
        """번호마다 한 줄인 답을 읽는다. 빠진 번호는 뒷받침 아님."""
        data = self.ask(prompt, lambda d: isinstance(d["checks"], list))
        found = {}
        for row in (data or {}).get("checks", []):
            if isinstance(row, dict) and isinstance(row.get("n"), int):
                found[row["n"]] = row
        out = []
        for n, text in enumerate(texts, 1):
            row = found.get(n, {})
            ok = row.get("supported") is True
            out.append(Check(text, ok, str(row.get("reason", "답 없음"))))
        return out

    def ask(self, prompt: str, valid) -> dict | None:
        """JSON을 받아 valid(data)로 모양을 확인한다. 깨지면 1회 더."""
        for attempt in range(MAX_ATTEMPTS):
            raw = self.llm.generate(prompt, system=SYSTEM,
                                    attempt=attempt).text
            try:
                data = json.loads(raw)
                if isinstance(data, dict) and valid(data):
                    return data
            except (ValueError, KeyError, TypeError):
                pass
        self.failures += 1
        return None


def calibrated(
    judge: Judge, correct_examples: tuple[Example, ...],
    faith_examples: tuple[Example, ...],
) -> Judge:
    """보정한 채점기: 같은 모델, 예시를 붙인 새 버전(judge-v2)."""
    return Judge(judge.llm, "judge-v2", correct_examples, faith_examples)


def frozen_v2(judge: Judge) -> Judge:
    """6장에서 보정한 judge-v2를 파일(judge-v2.json)에서 다시 만든다.
    7장부터는 이 채점기를 그대로 쓴다(바뀌면 1부와 비교할 수 없음)."""
    text = files("ragkit.eval").joinpath("judge-v2.json").read_text("utf-8")
    data = json.loads(text)
    v2 = calibrated(judge, tuple(Example(**e) for e in data["correct"]),
                    tuple(Example(**e) for e in data["faith"]))
    if v2.prompt_hash() != data["hash"]:
        raise ValueError(f"judge-v2 해시가 다릅니다: {v2.prompt_hash()} "
                         f"(기대 {data['hash']}). 채점 모델 설정을 확인")
    return v2


# ---- 두 번째 채점자: OpenAI GPT(결정 14)

class GptError(RuntimeError):
    """SDK가 없거나 OpenAI API가 요청을 거절했을 때."""


class GptLLM:
    """OpenAI Responses API로 생성 하나(6장 채점, 13장 답 바꿔 보기).

    CachedLLM에 그대로 넣을 수 있게 LLM과 같은 속성을 둔다. 임베딩은
    쓰지 않는다. openai는 선택 그룹(uv sync --group gpt)이라 처음 API를
    부를 때 import한다(캐시만 쓰면 설치·키 모두 필요 없음).
    """

    provider = "openai"  # 13장: 답 형식 설정을 고를 때 씀
    embed_model = ""  # 임베딩 없음
    embed_dim = 0

    def __init__(self, model: str = GPT_JUDGE_MODEL, client=None, *,
                 gen_config: dict | None = None):
        self.model = model
        self.gen_config = gen_config or {}
        self._client = client  # 테스트에서 가짜 클라이언트를 넣음

    @property
    def client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError:
                raise GptError("openai가 설치되어 있지 않습니다: "
                               "uv sync --locked --group gpt") from None
            # max_retries: 429·5xx 재시도(Gemini 쪽 attempts=4와 맞춤)
            self._client = OpenAI(api_key=read_openai_key(),
                                  max_retries=3)
        return self._client

    def generate(self, prompt: str, *,
                 system: str | None = None) -> Generation:
        # json_object 형식은 입력 메시지에 'json'이라는 말이 있어야
        # 해서 system을 instructions가 아닌 developer 메시지로 넣는다
        messages = []
        if system:
            messages.append({"role": "developer", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self._create(messages)
        u = response.usage
        usage = Usage(u.input_tokens, u.output_tokens) if u else Usage()
        return Generation(
            response.output_text, self.model, usage,
            finish_reason=_finish_reason(response),
            model_version=response.model,
        )

    def _create(self, messages: list[dict]):
        client = self.client  # 설치·키 확인이 여기서 먼저 일어난다
        try:
            return client.responses.create(
                model=self.model, input=messages, **self.gen_config)
        except Exception as e:
            # openai.APIStatusError(401·403·429 등)만 안내로 바꾼다
            status = getattr(e, "status_code", None)
            if status is None:
                raise
            raise GptError(f"OpenAI API 오류 {status}: "
                           f"{getattr(e, 'message', e)}") from None

    def embed_text(self, text: str, task) -> str:
        return text

    def embed(self, texts, *, task="document"):
        raise NotImplementedError("GptLLM은 채점(generate)에만 쓴다")


def _finish_reason(response) -> str | None:
    """캐시 규칙(STOP만 저장)에 맞춰 completed를 STOP으로 옮긴다."""
    if response.status == "completed":
        return "STOP"
    details = response.incomplete_details
    return getattr(details, "reason", None) or response.status
