"""8장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요)."""

from ragkit.labs import (
    article_split, bm25_small, keyword_ladder, keyword_params,
    name_confusion, tokenize_ko,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)


def test_bm25_small_by_hand(capsys, monkeypatch):
    out = run(bm25_small, capsys, monkeypatch)
    assert "  중도해지: {0: 1, 2: 3}" in out
    assert "  중도해지: 든 청크 2/3, IDF 0.470, 청크별 [0.218, 0.000, " \
        "0.318]" in out
    assert "[순위] 0(0.517) > 2(0.318) > 1(0.234)" in out


def test_tokenize_shows_spacing_failure(project, capsys, monkeypatch):
    out = run(tokenize_ko, capsys, monkeypatch)
    assert "    품사 고르기   ['제6조', '제11조', '제2항', '특약'," in out
    assert "  공백 분리 '대출이자' → ['대출이자']: 걸린 청크 0개, " \
        "상위 3 없음" in out
    assert "  품사 고르기 '대출이자' → ['대출', '이자']: 걸린 청크 56개" \
        in out
    assert "  품사 고르기 '대출 이자' → ['대출', '이자']: 걸린 청크 56개" \
        in out


def test_ladder_and_decision(project, capsys, monkeypatch):
    out = run(keyword_ladder, capsys, monkeypatch)
    assert "| 벡터 검색(7장 ⑤) | 0.67 [0.55, 0.78] | 0.79 [0.72, 0.86] | " \
        "0.97 [0.93, 1.00] | - | - |" in out
    assert "| BM25 공백 분리 | 0.45 [0.33, 0.57] |" in out
    assert "| BM25 형태소 | 0.30 [0.19, 0.40] |" in out
    assert "| 하이브리드 RRF | 0.60 [0.48, 0.72] | 0.75 [0.67, 0.82] | " \
        "1.00 [1.00, 1.00] | -0.07 [-0.16, +0.01] | " \
        "-0.04 [-0.10, +0.01] |" in out
    assert "  → 2부 기본 검색: 벡터 검색 유지, 9장 리랭커 후보 풀은 " \
        "하이브리드 RRF로 넓혀 다시 잰다" in out
    assert "같은 규칙을 넘은 칸: 없음" in out
    assert "| 하이브리드 RRF | 0.96 [0.90, 1.00] | 0.91 [0.73, 1.00] |" \
        in out
    assert "  RRF − 벡터 짝 차이: +0.03 [-0.01, +0.09]" in out
    assert "API 0회" in out


def test_article_split(project, capsys, monkeypatch):
    out = run(article_split, capsys, monkeypatch)
    assert "| f045 | 7 · 틀림 · 놓침 | 7 · 틀림 · 놓침 | 5 · 맞음 · 맞음 |" \
        in out
    assert "| f125 | 5 · 틀림 · 찾고도 틀림 |" in out
    assert "[벡터 검색(7장 ⑤)] 맞음 9, 놓침 1, 찾고도 틀림 1" in out
    assert "[하이브리드 RRF] 맞음 10, 놓침 0, 찾고도 틀림 1" in out
    assert "API 0회" in out


def test_name_confusion_finds_sibling(project, capsys, monkeypatch):
    out = run(name_confusion, capsys, monkeypatch)
    assert "[형제 상품] f089 체크카드로 국내에서" in out
    assert "  벡터 1위 0.744 pds-10 여울 체크카드 플러스 상품설명서" in out
    # 9장에서 품사 고르기에 W_SERIAL을 더해 사전 칸 순위가 바뀜(8장: 2·3)
    assert "  정답 근거 순위: 벡터 5 · BM25 품사 3 · BM25 + 사전 1 · " \
        "RRF 3 · RRF + 사전 2" in out
    assert "  벡터 검색 답(맞음): 여울 체크카드 플러스는 전월 실적 충족 시" \
        in out  # 묻지 않은 형제 상품을 먼저 말한다
    assert "[찾은 문항] 7개" in out
    assert "API 0회" in out


def test_params_do_not_flip_conclusion(project, capsys, monkeypatch):
    out = run(keyword_params, capsys, monkeypatch)
    # 9장에서 W_SERIAL을 더해 0.48 · 0.63 → 0.49 · 0.64
    assert "| 1.2 | 0.75 | Lucene·이 책 | 0.49 | 0.64 |" in out
    assert "| 60 | 0.60 | 0.75 |" in out
    assert "  벡터 검색(7장 ⑤): 0.67 | 0.79" in out
