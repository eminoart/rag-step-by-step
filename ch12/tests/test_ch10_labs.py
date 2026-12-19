"""10장 실습 명령을 캐시에서 재생해 확인한다(키·네트워크 불필요)."""

from ragkit.labs import (
    add_context, rewrite_query, transform_fail, transform_ladder,
)

from test_ch04_labs import project, run  # noqa: F401 (fixture 재사용)


def test_add_context_f099(project, capsys, monkeypatch):
    out = run(add_context, capsys, monkeypatch)
    assert "[pds-02 '여울 정기예금 상품설명서'] 벡터 검색 1위 → 문맥 " \
        "붙인 뒤 1위" in out
    assert "[ntc-01 '# 정기예금 기본금리 변경 안내'] 벡터 검색 5위 → " \
        "문맥 붙인 뒤 4위" in out
    assert "[색인 비용] 문맥 만들기 124회" in out
    assert "  합계 $0.0590(색인 때 한 번" in out
    assert "API 0회" in out


def test_rewrite_query_f099(project, capsys, monkeypatch):
    out = run(rewrite_query, capsys, monkeypatch)
    assert "[HyDE] 더 든 시간 0.79초" in out
    assert "    1. faq-01 예금·통장 자주 묻는 질문" in out
    assert "API 0회" in out


def test_transform_ladder_and_decision(project, capsys, monkeypatch):
    out = run(transform_ladder, capsys, monkeypatch)
    assert "[평가 세트] 짧은 질문 0/76, 줄임말 2/76, 이어 묻기 0/76, " \
        "대화체 49/76" in out
    assert "| 컨텍스트 검색 | 문서 쪽 | 0.69 [0.57, 0.79] | " \
        "0.82 [0.75, 0.88] |" in out
    assert "| HyDE | 질문 쪽 | 0.54 [0.42, 0.66] |" in out
    assert "| 재작성 | 0.47초 | 0.59초 | $0.09 | - |" in out
    assert "  → 어느 칸도 넘지 못함: 2부 기본은 벡터 검색 그대로" in out
    assert "  컨텍스트 검색: 0.93 [0.87, 0.99], 짝 차이 +0.00 " \
        "[-0.06, +0.06]" in out
    assert "| 정답성: 컨텍스트 검색 답 + 채점 | 143 |" in out
    assert "API 0회" in out


def test_transform_fail(project, capsys, monkeypatch):
    out = run(transform_fail, capsys, monkeypatch)
    assert "[HyDE가 1위를 망친 문항] 12개" in out
    assert "[숫자가 겹친 다른 문서] f073" in out
    assert "  숫자 3.40: 가짜 답에도, 1위 청크의 '- 우대 최고까지" \
        "(연 3.40%): 이자 34만 원'에도 있음" in out
    assert "| f100 | pds-13 | pds-13 | faq-07 | 1위 → 2위 |" in out
    assert "벡터 검색 15 → 컨텍스트 검색 15" in out
    assert "[컨텍스트 검색이 1위를 바꾼 문항] 고침 7(" in out
    assert "API 0회" in out
