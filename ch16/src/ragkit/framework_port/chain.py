"""LangChain 판 2부 파이프라인: 나누기 → 색인 → 검색 → 답.

설정(Settings, labs/ch16_rules.py)에 따라 숨은 기본값 후보를 LangChain
기본값으로 두거나 우리 값으로 맞춘다.
"""

import json
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore

from ragkit.framework_port.chat import ATTEMPT, JsonlChatCache, chat_model
from ragkit.framework_port.documents import (
    is_latest, piece_id, ragkit_pieces, split_documents, to_chunk,
    to_documents,
)
from ragkit.framework_port.embeddings import CachedEmbeddings
from ragkit.generate import (
    ANSWER_SCHEMA, MAX_ATTEMPTS, Answer, build_prompt, read_reply,
)
from ragkit.labs.ch16_rules import Settings
from ragkit.pipeline import SYSTEM, Hit

# langchain-classic 1.1.0 chains/question_answering/stuff_prompt.py의
# CHAT_PROMPT. 원본은 청크를 "\n\n"으로만 잇고, 여기서는 앞에 [번호]를 붙인다
CLASSIC_SYSTEM = (
    "Use the following pieces of context to answer the user's question."
    "\nIf you don't know the answer, just say that you don't know, "
    "don't try to make up an answer.\n----------------\n{context}"
)
DEFAULT_PROMPT = ChatPromptTemplate.from_messages(
    [("system", CLASSIC_SYSTEM), ("human", "{question}")])
RAGKIT_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "{prompt}")])
K_SEARCH = 10  # 검색 지표(MRR@10)용. 답에는 앞 k개만 넣는다


@dataclass
class Port:
    settings: Settings
    store: InMemoryVectorStore
    pieces: list[Document]
    model: object  # with_structured_output을 붙인 답 모델
    titles: dict[str, str]

    def search(self, question: str) -> list[tuple[Document, float]]:
        """벡터 검색 상위 10개. 버전 필터는 검색 전에 거른다."""
        latest = is_latest if self.settings.latest_only else None
        return self.store.similarity_search_with_score(
            question, k=K_SEARCH, filter=latest)

    def answer(self, question: str, found: list) -> Answer:
        """앞 k개로 답한다(형식 검사를 켜면 5장과 같이 1회 재시도)."""
        hits = [Hit(to_chunk(d), s) for d, s in found[:self.settings.k]]
        messages = self.messages(question, hits)
        tries = MAX_ATTEMPTS if self.settings.check_retry else 1
        first = ""
        for attempt in range(tries):
            token = ATTEMPT.set(attempt)
            try:
                reply = self.model.invoke(messages)
            finally:
                ATTEMPT.reset(token)
            raw = reply["raw"].text
            sentences, refused, problems = read_reply("json", raw, hits)
            if not self.settings.check_retry:
                problems = [p for p in problems if p == "JSON 깨짐"]
            if not problems:
                break
            first = first or raw
        if problems:
            return Answer((), True, "check", tuple(problems), attempt,
                          raw, first)
        stage = "llm" if refused else None
        return Answer(tuple(sentences), refused, stage, (), attempt,
                      raw, first)

    def messages(self, question: str, hits: list[Hit]):
        if self.settings.prompt == "ragkit":
            prompt = build_prompt("json", question, hits, self.titles)
            return RAGKIT_PROMPT.invoke({"prompt": prompt})
        context = "\n\n".join(f"[{n}] {h.chunk.text}"
                              for n, h in enumerate(hits, 1))
        return DEFAULT_PROMPT.invoke({"context": context,
                                      "question": question})


def build(settings: Settings, docs: list, embeddings: CachedEmbeddings,
          cache: JsonlChatCache) -> Port:
    """ragkit 문서 → 청크 → 색인, 그리고 답 모델."""
    if settings.ragkit_chunks:
        pieces = ragkit_pieces(docs)
    else:
        pieces = split_documents(to_documents(docs), settings.chunk_size,
                                 settings.chunk_overlap,
                                 settings.separators)
    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(pieces, ids=[piece_id(p) for p in pieces])
    model = chat_model(cache, settings.temperature)
    structured = model.with_structured_output(ANSWER_SCHEMA,
                                              include_raw=True)
    titles = {d.id: d.title for d in docs}
    return Port(settings, store, pieces, structured, titles)


def as_json(answer: Answer) -> str:
    """기록용: 답 문장·인용·거절."""
    return json.dumps({"sentences": [[s.text, list(s.citations)]
                                     for s in answer.sentences],
                       "refused": answer.refused}, ensure_ascii=False)
