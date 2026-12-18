"""HNSW 교육용 단순판(12장): 층 고르기 · 탐욕 탐색 · M · ef.

여러 층으로 된 이웃 그래프다. 위층일수록 점이 적어 멀리 건너뛴다.
  넣기  점마다 층을 무작위로 고른다(한 층 위로 갈 확률이 1/M).
        맨 위층부터 내려오며 가장 가까운 점을 따라가고(탐욕 탐색),
        자기 층부터 0층까지 층마다 가까운 점 M개와 잇는다.
        이웃이 넘치면(0층 2M, 위층 M) 가장 먼 것부터 끊는다.
  찾기  맨 위층 입구에서 탐욕으로 0층까지 내려온 뒤, 0층에서 후보를
        ef개까지 넓게 모아 그중 상위 k개를 돌려준다.
논문·FAISS판에 있는 이웃 고르기 휴리스틱과 지우기는 뺐다.
순수 파이썬이라 FAISS보다 아주 느리다. 원리와 재현율만 본다.
"""

import heapq
import math
import random

import numpy as np

from ragkit.index.base import Filter, best_k


class HNSWIndex:
    def __init__(self, M: int = 16, ef_construction: int = 40,
                 ef_search: int = 16, seed: int = 0):
        self.M = M
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.level_mult = 1 / math.log(M)  # 층 높이 분포(논문 mL)
        self.rng = random.Random(seed)

    @property
    def name(self) -> str:
        return f"HNSW 직접(M {self.M}, ef {self.ef_search})"

    # ---- 넣기

    def add(self, vectors: np.ndarray) -> None:
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.links: list[dict[int, list[int]]] = []  # links[층][점]
        self.entry, self.top = -1, -1
        for node in range(len(self.vectors)):
            self.insert(node)

    def pick_level(self) -> int:
        """0층이 가장 흔하고 위층일수록 드물다(지수 분포)."""
        return int(-math.log(1.0 - self.rng.random()) * self.level_mult)

    def insert(self, node: int) -> None:
        query, level = self.vectors[node], self.pick_level()
        while len(self.links) <= level:
            self.links.append({})
        entry = self.entry
        for layer in range(self.top, level, -1):  # 위층: 탐욕으로만
            entry = self.greedy(query, entry, layer)
        for layer in range(level, -1, -1):
            self.links[layer][node] = []
            if layer > self.top:  # 처음 생긴 층: 이을 점이 없다
                continue
            found = self.search_layer(query, entry, self.ef_construction,
                                      layer)
            for _, other in found[:self.M]:
                self.links[layer][node].append(other)
                self.connect(other, node, layer)
            entry = found[0][1]
        if level > self.top:
            self.entry, self.top = node, level

    def connect(self, node: int, new: int, layer: int) -> None:
        """node에서 new로도 잇는다. 넘치면 가장 먼 이웃을 끊는다."""
        limit = 2 * self.M if layer == 0 else self.M
        near = self.links[layer][node]
        near.append(new)
        if len(near) > limit:
            scores = self.vectors[near] @ self.vectors[node]
            keep = np.argsort(-scores)[:limit]
            self.links[layer][node] = [near[i] for i in keep]

    # ---- 찾기

    def greedy(self, query: np.ndarray, node: int, layer: int) -> int:
        """이웃 중 더 가까운 점이 없을 때까지 옮겨 간다."""
        best = float(self.vectors[node] @ query)
        while True:
            near = self.links[layer][node]
            if not near:
                return node
            scores = self.vectors[near] @ query
            i = int(np.argmax(scores))
            if scores[i] <= best:
                return node
            node, best = near[i], float(scores[i])

    def search_layer(self, query: np.ndarray, entry: int, ef: int,
                     layer: int, keep: Filter | None = None) -> list:
        """한 층에서 가까운 점을 ef개까지 모은다. [(점수, 번호)] 큰 순.
        keep이 있으면 그래프는 다 걷되 남길 점만 결과에 넣는다."""
        score = float(self.vectors[entry] @ query)
        todo = [(-score, entry)]  # 다음에 볼 점(가까운 것부터)
        found = []  # 지금까지 고른 ef개(가장 먼 것이 맨 앞)
        if keep is None or keep.mask[entry]:
            found.append((score, entry))
        seen = {entry}
        while todo:
            neg, node = heapq.heappop(todo)
            if len(found) >= ef and -neg < found[0][0]:
                break  # 남은 후보가 고른 것 중 가장 먼 것보다 멀다
            fresh = [n for n in self.links[layer][node] if n not in seen]
            seen.update(fresh)
            if not fresh:
                continue
            scores = (self.vectors[fresh] @ query).tolist()
            for other, s in zip(fresh, scores):
                if len(found) >= ef and s <= found[0][0]:
                    continue
                heapq.heappush(todo, (-s, other))
                if keep is None or keep.mask[other]:
                    heapq.heappush(found, (s, other))
                    if len(found) > ef:
                        heapq.heappop(found)
        return sorted(found, reverse=True)

    def search(self, queries: np.ndarray, k: int,
               keep: Filter | None = None):
        ids, scores = [], []
        ef = max(self.ef_search, k)
        for query in np.atleast_2d(queries):
            node = self.entry
            for layer in range(self.top, 0, -1):
                node = self.greedy(query, node, layer)
            found = self.search_layer(query, node, ef, 0, keep)
            top = best_k(np.array([n for _, n in found], dtype=np.int64),
                         np.array([s for s, _ in found], np.float32), k)
            ids.append(top[0])
            scores.append(top[1])
        return np.array(ids), np.array(scores)

    def nbytes(self) -> int:
        """벡터 + 이웃 번호(번호 하나 4바이트로 셈)."""
        edges = sum(len(v) for layer in self.links for v in layer.values())
        return self.vectors.nbytes + 4 * edges
