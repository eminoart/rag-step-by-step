"""11장·부록 ① 실습 명령을 캐시에서 재생해 확인한다.

키·네트워크·모델이 필요 없다(오픈 모델 벡터는 cache/ch11-open/,
미세조정 기록은 cache/ch11-train.json·ch11-rerank.jsonl).
"""

import json

import pytest

from ragkit.labs import (
    embed_compare, finetune_report, hard_negatives, leak_check, make_pairs,
    part2_report,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)


def test_embed_compare_four_cells(project, capsys, monkeypatch):
    out = run(embed_compare, capsys, monkeypatch)
    assert "| Gemini 임베딩(2부 기본) | 0.67 [0.55, 0.78] | " \
        "0.79 [0.72, 0.86] | 0.97 [0.93, 1.00] | - | - |" in out
    assert "| Gemini 768차원(참고) | 0.66 [0.54, 0.76] |" in out
    assert "| bge-m3 | 0.55 [0.43, 0.67] |" in out
    assert "| multilingual-e5-small | 0.55 [0.43, 0.67] |" in out
    assert "| Gemini 임베딩(2부 기본) | 3,072 | $0.0067(33,590토큰, " \
        "API) | 있음(Google) | 1,229MB |" in out
    assert "| multilingual-e5-small | 384 |" in out
    assert "API 0회" in out


def test_make_pairs_and_leak_filter(project, capsys, monkeypatch):
    out = run(make_pairs, capsys, monkeypatch)
    assert "[학습 쌍] 청크 124개 × 질문 3개 → 372쌍" in out
    assert "  걸린 쌍 29개 → 학습에 쓰는 쌍 343개" in out
    assert "| 질문 만들기(청크마다) | 124 | 44,269 · 10,332 | $0.0719 " \
        "| $0.1439 |" in out
    assert "API 0회" in out


def test_make_pairs_unknown_doc(project, capsys, monkeypatch):
    with pytest.raises(SystemExit) as e:
        run(make_pairs, capsys, monkeypatch, "--doc", "pds-99")
    assert "문서 pds-99의 학습 쌍이 없습니다" in str(e.value)


def test_hard_negatives_sibling_first(project, capsys, monkeypatch):
    out = run(hard_negatives, capsys, monkeypatch)
    assert "  형제 상품 170 · 다른 문서 173 · 같은 상품 다른 문서 0 · " \
        "못 찾음 0" in out
    assert "    네거티브 pds-10 여울 체크카드 플러스 상품설명서" \
        "(형제 상품)" in out


def test_finetune_report_effect_and_adoption(project, capsys,
                                             monkeypatch):
    out = run(finetune_report, capsys, monkeypatch)
    assert "| 미세조정 e5-small | 0.43 [0.31, 0.55] |" in out
    assert "  미세조정 e5-small: 채택 Hit@1 -0.24 [-0.37, -0.10]" in out
    assert "→ 못 넘음" in out
    assert "  → 2부 최종: 2부 기본 그대로(벡터 검색, 리랭커 없음)" in out
    assert "| e5-small(세 짝) | 343 |" in out
    assert "API 0회" in out


def test_finetune_report_without_training(project, capsys, monkeypatch):
    (project / "cache/ch11-train.json").unlink()
    with pytest.raises(SystemExit) as e:
        run(finetune_report, capsys, monkeypatch)
    assert "학습 기록이 없습니다: e5-small-ft" in str(e.value)


def test_leak_check_catches_mixed(project, capsys, monkeypatch):
    out = run(leak_check, capsys, monkeypatch)
    assert "| 미세조정(평가 질문 섞음) | 0.60 [0.48, 0.70] |" in out
    assert "  섞은 칸 − 통과 쌍 칸(부푼 폭): Hit@1 +0.16 " \
        "[+0.07, +0.27]" in out
    assert "  섞은 평가 질문 67개 중 67개, 원래 쌍 0개" in out


def test_leak_check_needs_leak_training(project, capsys, monkeypatch):
    path = project / "cache/ch11-train.json"
    log = json.loads(path.read_text("utf-8"))
    del log["e5-small-leak"]
    path.write_text(json.dumps(log), "utf-8")
    with pytest.raises(SystemExit) as e:
        run(leak_check, capsys, monkeypatch)
    assert "train_embed --leak" in str(e.value)


def test_part2_report_scoreboard(project, capsys, monkeypatch):
    out = run(part2_report, capsys, monkeypatch)
    assert "  8장 하이브리드: 못 넘음 → 벡터 검색 유지" in out
    assert "  11장 미세조정: e5-small·리랭커 A 모두 못 넘음 → " \
        "2부 기본 그대로" in out
    assert "| 정답성 | 0.60 [0.48, 0.72] | 0.93 [0.87, 0.99] | " \
        "0.93 [0.87, 0.99] | +0.33 [+0.19, +0.45] |" in out
    assert "API 0회" in out


# ---- 결과를 본 뒤 고친 칸(작가 결정 11, 판정 밖 참고)

def test_hard_negatives_drop_shared(project, capsys, monkeypatch):
    out = run(hard_negatives, capsys, monkeypatch, "--drop-shared")
    assert "같은 줄을 공유한 네거티브 102개(형제 상품 75 · 다른 문서 " \
        "27 · 같은 상품 다른 문서 0)" in out
    assert "  대체: 상위 10의 다음 후보로 바꿈 102개(형제 상품 52 · " \
        "다른 문서 49 · 같은 상품 다른 문서 1), 남은 후보가 없어 학습에서 " \
        "뺌 0개" in out
    assert "  형제 상품 147 · 다른 문서 195 · 같은 상품 다른 문서 1 · " \
        "못 찾음 0" in out
    assert "API 0회" in out


def test_finetune_report_reference_is_outside_verdict(project, capsys,
                                                       monkeypatch):
    out = run(finetune_report, capsys, monkeypatch)
    head, tail = out.split("  → 2부 최종: 2부 기본 그대로(벡터 검색, "
                           "리랭커 없음)\n")
    assert "거른 네거티브" not in head  # 판정 구역에는 없다
    assert tail.startswith("[결과를 본 뒤 고친 칸(판정 밖, 참고)] "
                           "정답 청크와 줄을 공유한 네거티브 102개")
    assert "| 미세조정 e5-small(거른 네거티브) | " in tail
    assert "| 미세조정 리랭커 A(거른 네거티브) | " in tail
    assert "API 0회" in tail


def test_finetune_report_without_reference(project, capsys, monkeypatch):
    (project / "cache/ch11-train-clean.json").unlink()
    out = run(finetune_report, capsys, monkeypatch)
    assert "고친 칸" not in out
    assert out.splitlines()[-2] == \
        "  → 2부 최종: 2부 기본 그대로(벡터 검색, 리랭커 없음)"
