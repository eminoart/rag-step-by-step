"""16장: 2부 최종 파이프라인을 LangChain 부품으로 다시 짠 판.

PDF 읽기(parse)와 평가 하네스(eval)는 ragkit 그대로 두고, 그 사이
청킹·임베딩·검색·생성만 LangChain에 맡긴다(13일차 작가 결정 3).

직접 짠 모듈 ↔ LangChain 부품
  docs·parse    ragkit 그대로 → Document로 옮김(documents.to_documents)
  chunk         RecursiveCharacterTextSplitter(langchain-text-splitters)
  embed         GoogleGenerativeAIEmbeddings(langchain-google-genai)
  search        InMemoryVectorStore(langchain-core),
                점수는 코사인 유사도(클수록 가까움)
  generate      ChatPromptTemplate + ChatGoogleGenerativeAI
                .with_structured_output(우리 답 스키마)
  cache         응답을 JSONL로 남기는 BaseCache·Embeddings 감싸기
                (키 없이 0원으로 다시 돌리려고. LangChain 기본은 캐시 없음)

설치: uv sync --locked --group framework (본 패키지 의존성에는 없음)
"""
