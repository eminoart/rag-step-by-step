"""12장 실습 명령을 캐시에서 재생해 확인한다.

키·네트워크가 필요 없다(임베딩 cache/ch12-embed.jsonl.gz, 합성·답·채점
cache/ch12-*.jsonl, 규모별 지연 기록 cache/ch12-scale.json). 지연(ms)은
CPU마다 달라서 숫자 대신 표의 칸과 판정만 본다.
"""

import csv
import json

import pytest
from qdrant_client.common import client_warnings

from ragkit.labs import (
    filter_fail, freeze_techdocs, hnsw_ladder, index_runs, index_verdict,
    ivf_ladder, latency_queries, make_techdocs_evalset, part3_baseline,
    permission, qdrant_swap, scale, shards, techdocs,
)

from test_ch04_labs import ROOT, SKIP, copy_project, run


@pytest.fixture
def project(monkeypatch, tmp_path):
    """4장 project와 같되 12장 문서·캐시까지 옮긴다."""
    copy_project(ROOT, tmp_path, ignore=SKIP)
    monkeypatch.chdir(tmp_path)
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("ragkit.config.find_dotenv", lambda **_: "")
    return tmp_path

DRAFT = "evalsets/techdocs-v1-draft.jsonl"
FROZEN = "evalsets/techdocs-v1.jsonl"
SET_LINE = "[평가 세트] techdocs-v1: 89문항"
SHEET = "evalsets/review/techdocs-v1-review.csv"


def unfreeze(project) -> None:
    """동결 전 상태로 되돌린다(동결 명령을 다시 시험할 때)."""
    (project / FROZEN).unlink()
    (project / "evalsets/techdocs-v1.meta.json").unlink()


def test_make_techdocs_evalset_replays_same_draft(project, capsys,
                                                  monkeypatch):
    before = (project / DRAFT).read_bytes()
    out = run(make_techdocs_evalset, capsys, monkeypatch)
    assert "[②·③ 합성] gemini-3.8-flash 222회, 인용 170개를 원문에서 " \
        "찾음" in out
    assert "[⑤ 고르기] 98문항(사실 30, 절차 20, 버전 v1.35 14, " \
        "버전 v1.36 16, 답 없음 18)" in out
    assert "[⑤ 사람 검토] 30문항" in out
    assert "API 0회" in out
    assert (project / DRAFT).read_bytes() == before


def review_all(project, verdict: str) -> None:
    path = project / SHEET
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["판정"] = verdict
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_freeze_needs_every_verdict(project, capsys, monkeypatch):
    unfreeze(project)
    review_all(project, "")
    with pytest.raises(SystemExit) as e:
        run(freeze_techdocs, capsys, monkeypatch, "--reviewer", "작가")
    assert "판정이 빠졌거나 틀렸습니다" in str(e.value)


def test_freeze_replays_review(project, capsys, monkeypatch):
    before = (project / FROZEN).read_bytes()
    unfreeze(project)
    out = run(freeze_techdocs, capsys, monkeypatch, "--reviewer",
              "편집장 1차 판정, 작가 확인")
    assert "[검토] 자동 유지 68, 유지 21, 버림 9" in out
    assert "[동결] 89문항(사실 53, 절차 20, 답 없음 16), 답 있음 73" in out
    assert (project / FROZEN).read_bytes() == before


def test_freeze_refuses_frozen_name(project, capsys, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run(freeze_techdocs, capsys, monkeypatch, "--reviewer", "작가")
    assert "이미 동결했습니다" in str(e.value)


def test_freeze_keeps_all_when_kept(project, capsys, monkeypatch):
    unfreeze(project)
    review_all(project, "유지")
    out = run(freeze_techdocs, capsys, monkeypatch, "--reviewer", "작가")
    assert "[검토] " in out and "유지 30" in out
    assert "[동결] 98문항" in out
    meta = json.loads((project / "evalsets/techdocs-v1.meta.json")
                      .read_text("utf-8"))
    assert meta["status"] == "frozen" and meta["reviewer"] == "작가"
    # 동결 뒤에는 출력 머리 줄의 평가 세트 이름도 바뀐다
    line = techdocs.evalset_line(techdocs.prepare())
    assert line.startswith("[평가 세트] techdocs-v1: 98문항")
    with pytest.raises(SystemExit) as e:
        run(freeze_techdocs, capsys, monkeypatch, "--reviewer", "작가")
    assert "이미 동결했습니다" in str(e.value)


def test_latency_queries_replay(project, capsys, monkeypatch):
    # 질의 묶음은 동결 전 초안 98문항으로 만들었다(점수표 밖이라 그대로 씀)
    unfreeze(project)
    before = (project / index_runs.LATENCY_SET).read_bytes()
    out = run(latency_queries, capsys, monkeypatch)
    assert "98개 + 변형 392개 = 490개, 버전이 든 질의 150개" in out
    assert "버전(또는 버전 없음)이 같은 것 392개" in out
    assert "API 0회" in out
    assert (project / index_runs.LATENCY_SET).read_bytes() == before


def test_part3_baseline_filter_recovers_old_version(project, capsys,
                                                     monkeypatch):
    out = run(part3_baseline, capsys, monkeypatch)
    assert "청크 12,113개(structure-500, 평균 364자)" in out
    assert "[평가 세트] techdocs-v1: 89문항(답 있음 73·답 없음 16)" in out
    assert "| Hit@1 | 0.42 [0.32, 0.53] | 0.51 [0.40, 0.62] | " \
        "+0.08 [+0.03, +0.15] |" in out
    assert "| 정답성 | 0.79 [0.70, 0.88] | 0.78 [0.68, 0.88] |" in out
    assert "  버전 v1.35(10문항): 0.00 → 0.60 · 0.00 → 0.67 · " \
        "0.60 → 0.50 |" in out
    assert "② 768차원(인덱스 실험 칸): Hit@1 0.52 [0.41, 0.63]" in out
    assert "API 0회" in out


def test_ivf_ladder_recall_rises_with_nprobe(project, capsys,
                                             monkeypatch):
    out = run(ivf_ladder, capsys, monkeypatch)
    assert SET_LINE in out
    assert "nlist 110(√N)" in out
    assert "| IVF 직접(nlist 110, nprobe 1) | 1% | 0.568 | 0.30 |" in out
    assert "| IVF 직접(nlist 110, nprobe 64) | 62% | 0.995 | 0.52 |" in out
    assert "| FAISS IVF(nlist 110, nprobe 16) | - | 0.947 |" in out
    assert "API 0회" in out


def test_hnsw_ladder_layers_and_recall(project, capsys, monkeypatch):
    out = run(hnsw_ladder, capsys, monkeypatch)
    assert SET_LINE in out
    assert "  층: 0층 12,113 · 1층 706 · 2층 45 · 3층 4" in out
    assert "| HNSW 직접(M 16, ef 16) | - | 0.907 |" in out
    assert "| FAISS HNSW(M 32, ef 64) | - | 0.988 |" in out
    assert "API 0회" in out


def test_scale_report_replays_record(project, capsys, monkeypatch):
    out = run(scale, capsys, monkeypatch)
    assert out.startswith("[기록] cache/ch12-scale.json에 저장된")
    assert "| 1,000,000 | 전수 768 |" in out
    assert "  미실행: 전수 3072 1,000,000개(메모리 부족)" in out
    assert "[결론] 전수 768: 300,000개(922MB)까지" in out
    assert "1,000,000개(3.07GB)에서 p95" in out
    assert "→ 전수로 50ms 안이었던 가장 큰 벡터 1.23GB, 넘은 가장 작은 " \
        "벡터 3.07GB." in out


def test_index_verdict_flat_now_ivf_at_target(project, capsys,
                                             monkeypatch):
    out = run(index_verdict, capsys, monkeypatch)
    assert SET_LINE in out
    assert "| FAISS HNSW(M 16, ef 64) | 0.975 | +0.00 · +0.00 |" in out
    assert "→ [지금 12,113개] 전수 p95" in out
    assert "세 조건을 넘은 후보 5개 → 전수(전수 메모리 37MB)" in out
    assert "세 조건을 넘은 후보 5개 → FAISS IVF(nlist 1000, " \
        "nprobe 64)" in out
    assert "  주의: nprobe 64에서 보는 군집 몫이 지금 64/110(58%)" in out
    assert "[3부 최종 칸] ② + 버전 필터(전수, 3,072차원): Hit@1 0.51 " \
        "[0.40, 0.62]" in out
    assert "API 0회" in out


def test_index_verdict_needs_scale_record(project, capsys, monkeypatch):
    (project / index_runs.SCALE_CACHE).unlink()
    with pytest.raises(SystemExit) as e:
        run(index_verdict, capsys, monkeypatch)
    assert "규모 기록이 없습니다" in str(e.value)


def test_qdrant_swap_same_as_flat(project, capsys, monkeypatch):
    def first_40(setup):  # 로컬 모드가 느려 질의 묶음 앞 40개만
        p = index_runs.probe(setup)
        return index_runs.Probe(p.queries[:40], p.keeps[:40], p.full[:40])

    monkeypatch.setattr(qdrant_swap, "probe", first_40)
    monkeypatch.setattr(client_warnings, "SEEN_MESSAGES", set())  # 한 번만
    out = run(qdrant_swap, capsys, monkeypatch)
    assert SET_LINE in out
    assert "[안내] Qdrant 로컬 모드는" in out
    assert "[같은 결과] 질의 40개 중" in out
    assert "ANN 재현율@10 1.000" in out
    assert "Qdrant 로컬  Hit@1 0.52 [0.41, 0.63]" in out
    assert "Local mode performs exact (brute-force) search" in out


def test_filter_fail_post_filter_halves_results(project, capsys,
                                                monkeypatch):
    out = run(filter_fail, capsys, monkeypatch)
    assert SET_LINE in out
    assert "| 1 | 사후 | 버전 v1.35(10) | 5.7 | 4 | 1 | 0 | 0.50 |" in out
    assert "| 1 | 사전 | 버전 v1.35(10) | 10.0 | 10 | 0 | 0 | 0.50 |" in out
    assert "[까닭] 청크 94%는 다른 버전에" in out


def test_permission_lab_pre_filter_leaks_nothing(project, capsys,
                                                 monkeypatch):
    out = run(permission, capsys, monkeypatch)
    assert SET_LINE in out
    assert "| 신입(전체 공개) | 없음 | 43.8% | 67 | 0 | 0.70(43) |" in out
    assert "| 신입(전체 공개) | 사후 | 0.0% | 0 | 31 | 0.70(43) |" in out
    assert "| 신입(전체 공개) | 사전 | 0.0% | 0 | 0 | 0.70(43) |" in out
    assert "| 외부인(없음) | 사전 | 0.0% | 0 | 89 | -(0) |" in out
    for line in out.splitlines():
        if "| 사전 |" in line:
            assert "| 사전 | 0.0% | 0 |" in line
    assert "API 0회" in out


def test_shards_merge_top_k(project, capsys, monkeypatch):
    out = run(shards, capsys, monkeypatch)
    assert "| FAISS 전수 × 4 | 1.000 |" in out
    assert "| FAISS HNSW(M 32, ef 64) × 4 | 0.999 |" in out
