"""전수 검색이 버거워지는 규모(12장): 늘린 벡터로 지연·메모리만 잰다.

uv run python -m ragkit.labs.scale            # 기록(cache/ch12-scale.json)
uv run python -m ragkit.labs.scale --fresh    # 이 CPU로 다시 잼(약 7분)

실제 3부 청크 벡터(768차원)를 복제해 잡음을 더한 벡터로 10만·30만·
100만 개를 만들고, 지연 측정 질의 묶음으로 질문 하나씩 검색 단계만
잰다(p50·p95). 전수(768·3,072차원)와 FAISS IVF·HNSW 사다리, 메모리.
늘린 벡터는 실제 분포가 아니라서 재현율은 재지 않는다(결정 2).
결과는 CPU·다른 작업에 따라 달라서 기록으로 남기고 재생한다.
"""

import argparse
import gc
import os
import time

from ragkit.index.base import retuned
from ragkit.index.faiss_store import FaissHNSW, FaissIVF
from ragkit.index.flat import FlatIndex
from ragkit.labs.fintech import print_cost
from ragkit.labs.index_rules import DIM, P95_LIMIT_MS, SIZES
from ragkit.labs.index_runs import (
    EF_CONSTRUCTION, EFS, HNSW_M, NPROBES, Probe, key_of, latency_ms, mb,
    nlist_for, probe, read_scale, save_scale, scaled, scaled_probe,
)
from ragkit.labs.techdocs import prepare

MAX_3072 = 300_000  # 3,072차원은 여기까지(100만 개면 12GB, 이 환경 15GB)


def measure(index, p, rows: list, size: int, built: float = 0.0):
    p50, p95 = latency_ms(index, p)
    rows.append({"size": size, "name": index.name, "key": key_of(index),
                 "p50": round(p50, 3),
                 "p95": round(p95, 3), "nbytes": index.nbytes(),
                 "build_s": round(built, 1)})
    print(f"  {size:>9,} {index.name:<31} p50 {p50:7.2f} p95 {p95:7.2f}"
          f" ms {mb(index.nbytes()):>8} 만들기 {built:6.1f}초", flush=True)


def built(index, vectors) -> float:
    start = time.perf_counter()
    index.add(vectors)
    return time.perf_counter() - start


def one_size(setup, p, size: int, rows: list) -> None:
    base = setup.corpus.cut(DIM)
    vectors = base if size == len(base) else scaled(base, size)
    sp = scaled_probe(setup, p, size)
    flat = FlatIndex(f"전수 {DIM}")
    measure(flat, sp, rows, size, built(flat, vectors))
    if size <= MAX_3072:
        full = setup.corpus.vectors
        wide = full if size == len(full) else scaled(full, size)
        flat3 = FlatIndex("전수 3072")
        q3 = Probe(sp.full, sp.keeps)
        measure(flat3, q3, rows, size, built(flat3, wide))
        del wide, flat3
        gc.collect()
    ivf = FaissIVF(nlist_for(size))
    took = built(ivf, vectors)
    for n in NPROBES:
        measure(retuned(ivf, nprobe=n), sp, rows, size, took)
    del ivf
    gc.collect()
    for m in HNSW_M:
        hnsw = FaissHNSW(m, ef_construction=EF_CONSTRUCTION)
        took = built(hnsw, vectors)
        for ef in EFS:
            measure(retuned(hnsw, ef_search=ef), sp, rows, size, took)
        del hnsw
        gc.collect()


def run_all(setup) -> dict:
    p = probe(setup)
    sizes = (len(setup.corpus.chunks), *SIZES)
    rows: list = []
    print(f"[측정] 질의 {len(p.queries)}개 하나씩, 상위 10, 버전 필터 포함")
    for size in sizes:
        one_size(setup, p, size, rows)
    return {"cpus": os.cpu_count(), "queries": len(p.queries),
            "measured": time.strftime("%Y-%m-%d"), "rows": rows,
            "not_run": [f"전수 3072 {s:,}개" for s in sizes
                        if s > MAX_3072]}


def report(data: dict) -> None:
    rows = data["rows"]
    print(f"[환경] CPU {data['cpus']}개, 질의 {data['queries']}개, "
          f"잰 날 {data['measured']}, 늘린 벡터는 재현율을 재지 않음")
    print("| 벡터 수 | 칸 | p50 ms | p95 ms | 메모리 | 만들기 초 |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['size']:,} | {r['name']} | {r['p50']:.2f} | "
              f"{r['p95']:.2f} | {mb(r['nbytes'])} | {r['build_s']:.1f} |")
    for item in data["not_run"]:
        print(f"  미실행: {item}(메모리 부족)")
    conclude(rows)


def conclude(rows: list) -> None:
    """전수 p95가 지연 목표를 처음 넘는 규모(768·3,072 각각)."""
    ok_bytes, over_bytes = [], []
    for name in (f"전수 {DIM}", "전수 3072"):
        mine = [r for r in rows if r["name"] == name]
        ok = [r for r in mine if r["p95"] <= P95_LIMIT_MS]
        over = [r for r in mine if r["p95"] > P95_LIMIT_MS]
        last = max(ok, key=lambda r: r["size"]) if ok else None
        first = min(over, key=lambda r: r["size"]) if over else None
        text = f"[결론] {name}: "
        if last:
            text += (f"{last['size']:,}개({mb(last['nbytes'])})까지 p95 "
                     f"{last['p95']:.1f}ms ≤ {P95_LIMIT_MS:.0f}ms")
        if first:
            text += (f", {first['size']:,}개({mb(first['nbytes'])})에서 "
                     f"p95 {first['p95']:.1f}ms로 넘음")
        elif last:
            text += ", 잰 규모 안에서는 넘지 않음"
        print(text)
        if last and first:
            ok_bytes.append(last["nbytes"])
            over_bytes.append(first["nbytes"])
    if ok_bytes:
        print(f"→ 전수로 {P95_LIMIT_MS:.0f}ms 안이었던 가장 큰 벡터 "
              f"{mb(max(ok_bytes))}, 넘은 가장 작은 벡터 "
              f"{mb(min(over_bytes))}. 이 CPU에서는 벡터가 그 사이를 "
              "넘으면 근사 인덱스가 필요하다")


def main() -> None:
    parser = argparse.ArgumentParser(description="규모별 지연·메모리")
    parser.add_argument("--fresh", action="store_true",
                        help="기록을 쓰지 않고 이 CPU로 다시 잰다")
    args = parser.parse_args()
    data = read_scale()
    if args.fresh or not data:
        setup = prepare()
        data = run_all(setup)
        save_scale(data)
        print_cost(setup.log)
    else:
        print("[기록] cache/ch12-scale.json에 저장된 측정값을 다시 보여 "
              "줍니다. 내 PC로 재려면 --fresh(4코어 약 7분, 메모리 16GB)")
    report(data)


if __name__ == "__main__":
    main()
