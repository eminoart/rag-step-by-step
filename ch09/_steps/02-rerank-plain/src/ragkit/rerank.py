"""다시 고르기(9장 단계 2 시점): 캐시·시간 재기 없이 가장 단순하게.

크로스 인코더는 (질문, 청크) 한 쌍을 함께 읽고 점수 하나를 낸다.
후보를 그 점수 순으로 다시 줄 세운다. 단계 3에서 캐시와 시간 재기를
더한 최종 파일로 바뀐다.
"""

from sentence_transformers import CrossEncoder

MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
REVISION = "1427fd652930e4ba29e8149678df786c240d8825"  # 모델 버전 고정


def load() -> CrossEncoder:
    return CrossEncoder(MODEL, revision=REVISION, device="cpu",
                        max_length=512)


def rerank(encoder, query: str, candidates: list, chunks: list) -> list:
    """후보 [(청크 번호, 점수), …]를 크로스 인코더 점수 순으로."""
    texts = [chunks[n].text for n, _ in candidates]
    scores = encoder.predict([(query, t) for t in texts])
    new = [(n, float(s)) for (n, _), s in zip(candidates, scores)]
    return sorted(new, key=lambda x: -x[1])
