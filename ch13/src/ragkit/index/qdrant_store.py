"""Qdrant 벡터 DB(12장): 같은 인터페이스로 갈아 끼우고 버전으로 거른다.

로컬 모드(QdrantClient(":memory:") 또는 path=)는 서버 없이 파이썬
안에서 돈다. 로컬 모드의 검색은 HNSW가 아니라 전수 검색이다:
qdrant-client 1.20.1 local/qdrant_local.py가 search_params를 주면
"Local mode performs exact (brute-force) search, so `search_params` has
no effect"라고 경고하고, local/local_collection.py는 모든 점수를 낸
뒤 필터 조건으로 건너뛰며 limit개를 채운다. 그래서 로컬 모드의 결과는
FlatIndex와 같아야 한다(테스트로 확인). 필터 조건도 점마다 파이썬이
따지므로 느리다. 로컬 모드는 개발·작은 문서용이고, 속도·HNSW 비교는
FAISS로 한다.

서버 모드(Docker로 띄운 Qdrant)는 server_client로 연결한다(선택, 이
책의 검증 환경에서는 실행하지 않음). 서버는 데이터가 충분히 크면
(세그먼트마다 indexing_threshold를 넘으면) HNSW를 만들고, 필터가
걸린 질의는 조건에 맞는 점 수를 보고 HNSW와 전수 중에서 고른다.

add는 부를 때마다 컬렉션을 새로 만든다. 이 객체가 만들지 않은 같은
이름의 컬렉션이 이미 있으면 지우지 않고 멈춘다(recreate=True일 때만
지움). 서버를 여럿이 같이 쓰면 남의 데이터를 지울 수 있어서다.
"""

import numpy as np
from qdrant_client import QdrantClient, models

from ragkit.index.base import LATEST, Filter, best_k

COLLECTION = "k8s-ko"
FIELD = "version"  # 버전 페이로드 이름
LATEST_FIELD = "latest"  # 최신 버전이면 True
GROUP_FIELD = "group"  # 공개 범위(권한, access.py)


class QdrantStore:
    name = "Qdrant 로컬"

    def __init__(self, client: QdrantClient | None = None,
                 payloads: list[dict] | None = None,
                 version_index: bool = False, hnsw_ef: int | None = None,
                 recreate: bool = False):
        self.client = client or QdrantClient(":memory:")
        self.payloads = payloads  # 점마다 {"version": …, "latest": …}
        # 권한으로 거르려면 "group"도(access.payload_of)
        self.version_index = version_index  # 서버 모드에서만 효과
        self.hnsw_ef = hnsw_ef  # 서버 모드 HNSW 탐색 폭(로컬은 무시)
        self.recreate = recreate  # 있던 컬렉션을 지워도 되는지
        self.made = False  # 이 객체가 컬렉션을 만들었는지

    def add(self, vectors: np.ndarray) -> None:
        self.drop_old()
        self.client.create_collection(COLLECTION, models.VectorParams(
            size=vectors.shape[1], distance=models.Distance.DOT))
        self.made = True
        if self.version_index:  # 점을 넣기 전에 만든다
            add_version_index(self.client)
        self.client.upload_collection(
            COLLECTION, vectors=np.asarray(vectors, np.float32),
            payload=self.payloads, ids=range(len(vectors)),
            wait=True)  # 서버 모드: 반영될 때까지 기다림
        stored = self.client.count(COLLECTION, exact=True).count
        if stored != len(vectors):
            raise RuntimeError(f"Qdrant에 점 {stored}개가 들어감"
                               f"(넣은 것 {len(vectors)}개)")
        self.size = len(vectors)
        self.dim = vectors.shape[1]

    def drop_old(self) -> None:
        """같은 이름의 컬렉션은 내가 만든 것이거나 recreate일 때만 지운다."""
        if not self.client.collection_exists(COLLECTION):
            return
        if not (self.made or self.recreate):
            raise RuntimeError(
                f"컬렉션 {COLLECTION!r}이 이미 있습니다. 지우고 새로 "
                "만들려면 QdrantStore(..., recreate=True)")
        self.client.delete_collection(COLLECTION)

    def condition(self, keep: Filter | None):
        """버전 필터(+권한)를 Qdrant 페이로드 조건으로."""
        if keep is None:
            return None
        if keep.groups is None:
            return self.version_condition(keep)
        groups = match_any(GROUP_FIELD, sorted(keep.groups))
        # 버전 조건 AND 권한 조건
        return models.Filter(must=[self.version_condition(keep), groups])

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None):
        ids, scores = [], []
        for query in np.atleast_2d(queries):
            found = self.client.query_points(
                COLLECTION, query=query.tolist(), limit=k,
                query_filter=self.condition(keep),
                search_params=self.search_params()).points
            top = best_k(np.array([p.id for p in found], dtype=np.int64),
                         np.array([p.score for p in found], np.float32),
                         k)
            ids.append(top[0])
            scores.append(top[1])
        return np.array(ids), np.array(scores)

    def version_condition(self, keep: Filter) -> models.Filter:
        """버전 필터. 버전도 최신 버전도 아니면 번호 목록
        (로컬 모드에서는 번호 수천 개 목록이 아주 느리다)."""
        if keep.version is not None:
            return match(FIELD, keep.version)
        if keep.name == LATEST:
            return match(LATEST_FIELD, True)
        ids = keep.ids.tolist()
        return models.Filter(must=[models.HasIdCondition(has_id=ids)])

    def search_params(self):
        if self.hnsw_ef is None:
            return None
        return models.SearchParams(hnsw_ef=self.hnsw_ef)

    def nbytes(self) -> int:
        """벡터 부분만(float32). 페이로드·파이썬 객체는 세지 않는다."""
        return self.size * self.dim * 4


def match(key: str, value) -> models.Filter:
    return models.Filter(must=[models.FieldCondition(
        key=key, match=models.MatchValue(value=value))])


def match_any(key: str, values: list) -> models.Filter:
    """values 가운데 하나와 같으면(빈 목록이면 아무것도 안 맞음)."""
    return models.Filter(must=[models.FieldCondition(
        key=key, match=models.MatchAny(any=values))])


def server_client(url: str = "http://localhost:6333") -> QdrantClient:
    """서버 모드(선택, 미실행). 내 컴퓨터에서만 열리게 띄운다:
      docker run -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.20.3
    이렇게 띄운 서버는 API 키가 없다(Qdrant 문서 Security: 기본 설정은
    안전하지 않음). 다른 컴퓨터에서 접속하게 열려면 서버에
    QDRANT__SERVICE__API_KEY를 주고 QdrantClient(url, api_key=...)로
    연결한다(키는 환경 변수에서 읽고 코드에 쓰지 않는다).
    그 뒤 QdrantStore(server_client(), payloads, version_index=True,
    hnsw_ef=64). 버전 필터용 페이로드 인덱스는 점을 넣기 전에 만든다
    (필터용 간선이 그 뒤에 만든 그래프에만 생긴다, Qdrant 문서
    Indexing)."""
    return QdrantClient(url=url)


def add_version_index(client: QdrantClient) -> None:
    """서버 모드에서 버전 필드에 페이로드 인덱스(로컬 모드에선 효과 없음)."""
    client.create_payload_index(COLLECTION, FIELD,
                                models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, LATEST_FIELD,
                                models.PayloadSchemaType.BOOL)
