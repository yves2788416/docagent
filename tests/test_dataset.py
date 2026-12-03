"""数据集读写：格式错了要在读的时候就报错，不要带病往下跑。"""

from __future__ import annotations

import json

import pytest

from docagent.dataset import Sample, load_jsonl, save_jsonl


def test_roundtrip(tmp_path):
    path = tmp_path / "data.jsonl"
    samples = [
        Sample(id="a", text="第一份", gold={"x": 1}),
        Sample(id="b", text="第二份\n带换行", gold={"x": 2}, source="手工"),
    ]

    assert save_jsonl(path, samples) == 2
    loaded = load_jsonl(path)

    assert [item.id for item in loaded] == ["a", "b"]
    assert loaded[1].text == "第二份\n带换行"
    assert loaded[1].source == "手工"


def test_blank_lines_and_comments_are_skipped(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        '# 这是注释\n{"id": "a", "text": "t", "gold": {}}\n\n',
        encoding="utf-8",
    )

    assert len(load_jsonl(path)) == 1


def test_broken_json_reports_line_number(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": "a", "text": "t"}\n{不是 JSON}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="第 2 行"):
        load_jsonl(path)


def test_missing_required_keys(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps({"id": "a"}) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="缺少 id 或 text"):
        load_jsonl(path)


def test_empty_file_is_rejected(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("\n", encoding="utf-8")

    with pytest.raises(ValueError, match="没有任何样本"):
        load_jsonl(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_jsonl(tmp_path / "nope.jsonl")