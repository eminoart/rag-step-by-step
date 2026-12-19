"""권한 규칙(12장): 청크마다 공개 범위를 붙이고 사용자 권한으로 거른다.

쿠버네티스 문서는 모두 공개 문서라 실제 권한이 없다. 실습을 위해
문서 경로의 첫 폴더로 가상의 공개 범위를 정한다. 무작위가 아니라
규칙이라 언제 돌려도 같은 청크가 같은 범위를 받는다.

  public  전체 공개   concepts·tutorials·setup·home, 맨 위 _index
  ops     운영팀      tasks(클러스터 운영 절차)
  dev     개발팀      reference(API·명령 참조)
  docs    문서팀      contribute(문서 기여 안내)
목록에 없는 폴더는 private(아무 권한으로도 안 보임): 모르면 막는다.

실무에서는 원본 시스템(위키·드라이브)의 접근 목록을 색인할 때 함께
옮기고, 원본 권한이 바뀌면 페이로드도 다시 쓴다.
"""

import numpy as np

PUBLIC, OPS, DEV, DOCS = "public", "ops", "dev", "docs"
PRIVATE = "private"  # 규칙에 없는 폴더
GROUP_OF_FOLDER = {
    "concepts": PUBLIC, "tutorials": PUBLIC, "setup": PUBLIC,
    "home": PUBLIC, "_index": PUBLIC,
    "tasks": OPS, "reference": DEV, "contribute": DOCS,
}
GROUP_NAMES = {PUBLIC: "전체 공개", OPS: "운영팀", DEV: "개발팀",
               DOCS: "문서팀", PRIVATE: "비공개"}


def group_of(doc_id: str) -> str:
    """문서 id '<버전>/<경로>'의 첫 폴더로 공개 범위를 정한다."""
    folder = doc_id.split("/")[1]
    return GROUP_OF_FOLDER.get(folder, PRIVATE)


def allowed(chunks: list, groups: frozenset[str]) -> np.ndarray:
    """groups(사용자 권한)로 볼 수 있는 청크면 참."""
    return np.array([group_of(c.doc_id) in groups for c in chunks],
                    dtype=bool)


def payload_of(chunk) -> dict:
    """Qdrant 페이로드: 버전·최신 여부·공개 범위."""
    return {"version": chunk.meta["version"],
            "latest": chunk.meta["status"] != "superseded",
            "group": group_of(chunk.doc_id)}
