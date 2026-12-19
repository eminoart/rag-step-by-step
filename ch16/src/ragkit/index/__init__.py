"""벡터 인덱스(12장)와 검색 색인 저장(2장).

  base         공통 인터페이스(add·search·nbytes)와 버전 필터(Filter)
  flat         numpy 전수 검색(3장 dense_search를 인터페이스에 맞춤)
  ivf          IVF 직접 짜기: k-means로 군집을 나누고 nprobe개만 본다
  hnsw         HNSW 교육용 단순판: 층 고르기·탐욕 탐색·M·ef
  faiss_store  FAISS(IndexFlatIP·IndexIVFFlat·IndexHNSWFlat)
  qdrant_store Qdrant 로컬 모드(내부는 전수 검색) + 버전 필터
  saved        2장 색인 파일 저장·읽기(옛 ragkit/index.py)
"""

import sys
from pathlib import Path

from ragkit.index.saved import index_meta, load_index, save_index

__all__ = ["index_meta", "load_index", "save_index"]

# 11장 폴더에 12장을 덮어쓰면 옛 파일이 남는다(이 폴더가 대신함)
OLD_MODULE = Path(__file__).parents[1] / "index.py"
if OLD_MODULE.exists():
    print("[주의] 11장의 src/ragkit/index.py가 남아 있습니다. 12장부터는 "
          "src/ragkit/index/ 폴더가 대신하므로 이 파일을 지우세요"
          "(고쳐도 아무 효과가 없습니다).", file=sys.stderr)
