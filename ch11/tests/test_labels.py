"""6장 labels.py: 층 나눠 뽑기, 보정/확인 나눔, 시트 쓰고 읽기."""

import pytest

from ragkit.eval.labels import (
    CALIBRATE, VALIDATE, LabelError, draw, read_labels,
    sheet_order, split, write_csv, write_markdown,
)

POOLS = {"의심": [f"d{n}" for n in range(9)] + ["q04"],
         "맞음": [f"r{n}" for n in range(30)] + ["d1"],
         "불가": [f"u{n}" for n in range(10)]}
QUOTA = {"의심": 4, "맞음": 6, "불가": 2}


def test_draw_is_seeded_and_keeps_must_and_no_overlap():
    one = draw(POOLS, QUOTA, must=("q04",))
    assert one == draw(POOLS, QUOTA, must=("q04",))
    assert "q04" in one["의심"] and len(one["맞음"]) == 6
    picked = [i for ids in one.values() for i in ids]
    assert len(picked) == len(set(picked)) == 12
    with pytest.raises(ValueError):
        draw(POOLS, {"불가": 11})


def test_split_follows_group_shares_and_keeps_items():
    sample = draw(POOLS, QUOTA, must=("q04",))
    where = split(sample, 4, keep=("q04",))
    assert sum(v == CALIBRATE for v in where.values()) == 4
    assert where["q04"] == VALIDATE
    cal = {g: sum(where[i] == CALIBRATE for i in ids)
           for g, ids in sample.items()}
    assert cal == {"의심": 1, "맞음": 2, "불가": 1}  # 4·6·2 × 4/12


def test_sheet_order_mixes_groups():
    ids = ["a", "b", "c", "d", "e"]
    order = sheet_order(ids)
    assert sorted(order) == ids and order == sheet_order(ids)


def row(n, i, **labels):
    return {"번호": n, "id": i, "질문": "q", "기대 답": "e", "답": "a",
            "인용 청크": "[1] reg-01 제목\n줄1\n\n줄2",
            "정답성": "", "충실도": "", "이유": ""} | labels


def test_csv_round_trip_and_validation(tmp_path):
    path = tmp_path / "s.csv"
    write_csv(path, [row(1, "q1", 정답성="맞음", 충실도="일부",
                         이유="조건 하나 빠짐"), row(2, "q2")])
    labels = read_labels(path)
    assert labels["q1"].done() and labels["q1"].faith == "일부"
    assert not labels["q2"].done()
    write_csv(path, [row(1, "q1", 정답성="부분")])
    with pytest.raises(LabelError, match="q1 정답성 '부분'"):
        read_labels(path)


def test_markdown_has_rubric_and_no_judge_columns(tmp_path):
    path = tmp_path / "s.md"
    write_markdown(path, [row(1, "q1")], "시트")
    text = path.read_text("utf-8")
    assert "## 채점 기준(4줄)" in text and "4. 답의 길이" in text
    assert "  > 줄1\n  >\n  > 줄2" in text
    assert "채점기" not in text.split("## 문항")[1]
