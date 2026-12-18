"""14장 단위 테스트(1단계): 법령 읽기·조문 청크, 평가 세트 합성 점검,
판정 규칙. 네트워크·키가 필요 없다(저장소의 data/law-kr 사본을 읽는다).
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from ragkit.eval.evalset import EvalItem
from ragkit.eval.law_set import (
    MULTI, NONE, SINGLE, Candidate, Task, article_shortcut, checks,
    level_words, one_article_numbers, read_partners, read_question,
    rule_check, sample_tasks, tag_text, to_item,
)
from ragkit.labs import graph_rules as rules
from ragkit.law import (
    clean, deleted_articles, marks_in, pack, read_laws, split_articles,
    table_of_contents,
)

ROOT = Path(__file__).parents[1]
LAW = ROOT / "data/law-kr"


@pytest.fixture(scope="module")
def laws():
    return read_laws(LAW)


@pytest.fixture(scope="module")
def docs(laws):
    return {d.id: d for d in laws[1]}


# ---- 원문 사본

def test_law_files_match_pinned_sha256():
    path = ROOT / "scripts/fetch_law.py"  # 패키지 밖 스크립트
    spec = importlib.util.spec_from_file_location("fetch_law", path)
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    for name, (_, expected) in fetch.FILES.items():
        data = (LAW / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected


# ---- 읽기와 청크

def test_reads_three_laws_with_effective_dates(laws):
    files, _ = laws
    assert [(f.prefix, f.kind, f.effective, f.mst) for f in files] == [
        ("법", "법률", "2026-10-02", "290781"),
        ("영", "대통령령", "2026-12-08", "292561"),
        ("규칙", "고용노동부령", "2026-12-08", "292661"),
    ]


def test_article_counts_skip_deleted(laws):
    _, articles = laws
    count = {p: sum(d.meta["prefix"] == p for d in articles)
             for p in ("법", "영", "규칙")}
    assert count == {"법": 128, "영": 74, "규칙": 21}
    gone = deleted_articles(LAW)
    assert len(gone) == 13 and "법:35" in gone and "법:102의2" in gone


def test_article_ids_titles_and_meta(docs):
    d = docs["법:43의2"]
    assert d.title == "근로기준법 제43조의2(체불사업주 명단 공개)"
    assert d.meta["article"] == "제43조의2"
    assert d.meta["chapter"] == "제3장 임금"
    assert docs["영:30"].title.startswith("근로기준법 시행령 제30조")
    assert docs["법:60"].text.startswith(
        "① 사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일의")


def test_clean_removes_markup_and_history():
    lines = ["**①** 이 법에서 <개정 2018.3.20, 2019.1.15>", "",
             "  1\\. 임금", "  3\\. 삭제 <2018.6.29>"]
    assert clean(lines) == "① 이 법에서\n1. 임금\n3. 삭제"


def test_no_part_after_addenda(docs):
    assert not any("부칙" in d.title for d in docs.values())
    assert all("<개정" not in d.text for d in docs.values())


def test_chunks_keep_title_and_split_long_articles(laws):
    _, articles = laws
    chunks = split_articles(articles)
    assert len(chunks) == 235
    assert all(c.text.startswith(c.meta["section"] + "\n")
               for c in chunks)
    mine = [c for c in chunks if c.doc_id == "법:60"]
    assert [c.meta["paragraphs"] for c in mine] == ["①~⑥", "⑦~⑨"]
    doc = {d.id: d for d in articles}["법:60"]
    for c in mine:
        body = c.text.split("\n", 1)[1]
        assert doc.text[c.start:c.end] == body


def test_pack_never_cuts_inside_a_paragraph():
    assert pack([(0, 200), (200, 450), (450, 1100), (1100, 1200)],
                500) == [(0, 450), (450, 1100), (1100, 1200)]
    assert marks_in("① 가\n② 나\n③ 다") == "①~③"
    assert marks_in("본문만") == ""


def test_table_of_contents_one_line_per_article(docs):
    toc = table_of_contents(list(docs.values())).splitlines()
    assert len(toc) == 223
    assert "법:60 근로기준법 제60조(연차 유급휴가)" in toc


# ---- 평가 세트 합성(그래프를 쓰지 않음)

def test_sample_tasks_follow_plan(laws):
    tasks = sample_tasks(laws[1])
    assert len(tasks) == 155
    assert sum(t.type == MULTI for t in tasks) == 70
    assert sum(t.type == NONE for t in tasks) == 20
    assert tasks == sample_tasks(laws[1])  # 시드 0이면 같은 일


def test_law_set_does_not_import_graph():
    source = (ROOT / "src/ragkit/eval/law_set.py").read_text("utf-8")
    assert "import graph" not in source and "graph_rules" not in source


def multi_cand(docs, quotes, answer="15일을 줍니다."):
    cand = Candidate(Task("l001", MULTI, "real", "법:60"))
    text = json.dumps({"question": "입사 3년 차 연차는 며칠이에요?",
                       "answer": answer, "quotes": quotes},
                      ensure_ascii=False)
    read_question(cand, text, docs, ["법:60", "영:33"])
    return cand


def test_read_partners_checks_ids(docs):
    cand = Candidate(Task("l001", MULTI, "real", "법:60"))
    read_partners(cand, '{"partners": ["영:33", "법:60"], "why": "가"}',
                  docs)
    assert cand.partners == ["영:33"] and cand.problem is None
    bad = Candidate(Task("l002", MULTI, "real", "법:60"))
    read_partners(bad, '{"partners": ["영:999"]}', docs)
    assert bad.problem == "① 고른 조문 id 없음"


def test_quotes_must_be_in_given_articles(docs):
    q60 = "사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일의 유급휴가를 " \
          "주어야 한다."
    cand = multi_cand(docs, [{"article": "법:61", "quote": q60}])
    assert cand.problem == "③ 근거 조문 id 없음"
    cand = multi_cand(docs, [{"article": "영:33", "quote": q60}])
    assert cand.problem == "③ 인용이 원문에 없음"


def test_multi_hop_needs_two_articles(docs):
    q60 = "사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일의 유급휴가를 " \
          "주어야 한다."
    cand = multi_cand(docs, [{"article": "법:60", "quote": q60}])
    assert cand.problem is None
    rule_check(cand)
    assert cand.problem == "④ 다중 홉인데 근거 조문 1개"


def test_skip_reply_is_a_refusal(docs):
    cand = Candidate(Task("l003", SINGLE, "demo", "법:60"))
    read_question(cand, '{"skip": "질문거리 없음"}', docs, ["법:60"])
    assert cand.problem == "② 합성 거절"


def test_check_columns(docs):
    q60 = "사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일의 유급휴가를 " \
          "주어야 한다."
    q33 = docs["영:33"].text.split("\n")[0][2:40]
    cand = multi_cand(docs, [{"article": "법:60", "quote": q60},
                             {"article": "영:33", "quote": q33}])
    item = to_item(cand)
    assert item.tags["articles"] == ["법:60", "영:33"]
    assert item.tags["delegation"] is True
    assert tag_text(item) == "다중 홉 · 위임"
    got = checks(item, docs)
    assert got["근거 id 존재"] == "예" and got["근거 조문 수"] == "2"
    assert got["한 조문 숫자"] == "법:60"  # 답의 15일이 법:60 인용에만
    assert article_shortcut("제60조에 따른 휴가는?") == "제60조"
    assert article_shortcut("법 60조의2 기준") == "60조의2"
    assert article_shortcut("연차 15일") == ""
    assert level_words("시행령에서 정한 기준") == "시행령"


def test_one_article_numbers_only_for_multi(docs):
    item = EvalItem("x", "질문", "15일", [], True,
                    {"type": SINGLE, "articles": ["법:60"]})
    assert one_article_numbers(item) == ""


# ---- 판정 규칙(결과 전에 고정)

def cand(name="그래프 2홉 + 고침", low=0.01, high=0.0, p95=1500.0,
         usd=0.0010):
    return rules.Candidate(name, low, high, p95, usd, 900.0, 0.0006)


def test_rule_values_fixed():
    assert rules.START_K + rules.EXPAND_CAP == rules.K == 5
    assert rules.FIX_EDGES == ("참조", "위임")
    assert rules.LATENCY_ADD_MAX_MS == 1000.0
    assert rules.COST_RATIO_MAX == 2.0
    assert rules.CANDIDATES == ("그래프 1홉", "그래프 2홉",
                                "그래프 2홉 + 고침", "LLM 개념 그래프")


def test_rule_conditions():
    assert all(rules.checks(cand()).values())
    assert not rules.checks(cand(low=0.0))["①"]  # 아래 끝이 0이면 못 넘음
    assert not rules.checks(cand(high=-0.01))["②"]
    assert not rules.checks(cand(p95=1901.0))["③"]  # 추가 1,001ms
    assert not rules.checks(cand(usd=0.0013))["③"]  # 2배 넘음


def test_choose_cheapest_or_no_graph():
    a = cand("그래프 1홉", usd=0.0011)
    b = cand("LLM 개념 그래프", usd=0.0009)
    assert rules.choose([a, b]) == "LLM 개념 그래프"
    assert rules.choose([cand(low=-0.1)]) == rules.NO_GRAPH
    # 참고 칸(하이브리드)은 넘어도 고르지 않는다
    assert rules.choose([cand("하이브리드")]) == rules.NO_GRAPH


# ---- 2차 다중 홉(추가 묶음)과 바뀐 동결 규칙

def test_extra_tasks_prefer_unused_seeds(laws):
    from ragkit.eval.law_set import EXTRA_TASKS, extra_tasks
    first = sample_tasks(laws[1])
    extra = extra_tasks(laws[1], first)
    assert len(extra) == EXTRA_TASKS and extra[0].id == "a001"
    used = {t.seed for t in first}
    fresh = [t for t in extra if t.seed not in used]
    assert extra[:len(fresh)] == fresh  # 안 쓴 조문이 앞에
    multi_seeds = {t.seed for t in first if t.type == MULTI}
    assert not any(t.seed in multi_seeds for t in extra)


def test_read_parts_needs_missing_for_each_article(docs):
    from ragkit.eval.law_set import parts_text, read_parts
    q60 = "사용자는 1년간 80퍼센트 이상 출근한 근로자에게 15일의 유급휴가를 " \
          "주어야 한다."
    q33 = docs["영:33"].text.split("\n")[0][2:40]
    quotes = [{"article": "법:60", "quote": q60},
              {"article": "영:33", "quote": q33}]
    good = [{"article": "법:60", "alone": "15일", "missing": "일수"},
            {"article": "영:33", "alone": "가", "missing": "방법"}]
    found = {}
    for name, parts in (("good", good), ("half", good[:1])):
        cand = multi_cand(docs, quotes)
        text = json.dumps({"question": "q", "answer": "a",
                           "quotes": quotes, "parts": parts},
                          ensure_ascii=False)
        read_parts(cand, text)
        found[name] = cand
    assert found["good"].problem is None
    assert found["half"].problem == "④ 나뉨 설명 없음"
    item = to_item(found["good"])
    assert parts_text(item) == "법:60 없으면: 일수\n영:33 없으면: 방법"


def law_item(item_id, kind):
    return EvalItem(item_id, "질문", "답", [], kind != NONE,
                    {"type": kind, "articles": [], "delegation": False})


def test_freeze_rule_appends_every_judged_multi():
    from ragkit.labs import freeze_law
    draft = [law_item("l1", MULTI), law_item("l2", NONE),
             law_item("l3", SINGLE)]
    reserve = [law_item("l8", NONE), law_item("l9", MULTI),
               law_item("l7", SINGLE)]
    extra = [law_item("a001", MULTI), law_item("a002", MULTI)]
    rows = [{"id": i, "묶음": g, "판정": v} for i, g, v in (
        ("l1", "본", "버림"), ("l2", "본", "버림"), ("l3", "본", "유지"),
        ("l8", "예비", "유지"), ("l9", "예비", "유지"),
        ("l7", "예비", "유지"), ("a001", "추가", "유지"),
        ("a002", "추가", ""))]
    kept, tally, _ = freeze_law.apply(draft, reserve, extra, rows, {})
    assert [i.id for i in kept] == ["l3", "l8", "l9", "a001"]
    assert tally["예비로 채움"] == 1  # 답 없음 자리만 채움
    assert tally["다중 홉 덧붙임(예비)"] == 1
    assert tally["다중 홉 덧붙임(추가)"] == 1  # 판정 빈 a002는 안 씀
