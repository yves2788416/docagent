"""抽取：JSON 解析要稳，失败要落地成结果而不是异常。"""

from __future__ import annotations

import pytest

from docagent.llm import LLMError


def test_parse_json_handles_code_fence():
    from docagent.extract import Extractor

    text = '好的：\n```json\n{"a": "x", "b": 1}\n```'
    assert Extractor.parse_json(text) == {"a": "x", "b": 1}


def test_parse_json_handles_prose_around_object():
    from docagent.extract import Extractor

    assert Extractor.parse_json('结果是 {"a": "x"} 以上') == {"a": "x"}


def test_parse_json_rejects_non_json():
    from docagent.extract import Extractor

    with pytest.raises(ValueError, match="没有找到 JSON"):
        Extractor.parse_json("我不知道")


def test_extract_normalizes_through_schema(make_extractor):
    extractor = make_extractor(['{"a": "  x  ", "b": "1,234.50"}'])

    result = extractor.extract("单据", "s1")

    assert result.ok
    assert result.values["a"] == "x"
    assert result.values["b"] == 1234.5


def test_missing_required_field_marks_for_review(make_extractor):
    extractor = make_extractor(['{"b": 1}'])

    result = extractor.extract("单据", "s1")

    assert result.needs_review
    assert "a" in result.problems
    assert result.values["a"] is None


def test_llm_failure_becomes_error_not_exception(make_extractor):
    extractor = make_extractor([LLMError("连接被拒绝")])

    result = extractor.extract("单据", "s1")

    assert result.error == "连接被拒绝"
    assert not result.ok
    assert result.values == {"a": None, "b": None}


def test_unparsable_response_becomes_error(make_extractor):
    extractor = make_extractor(["完全不是 JSON"])

    result = extractor.extract("单据", "s1")

    assert "没有找到 JSON" in result.error
    assert result.raw_response == "完全不是 JSON"


def test_prompt_contains_field_signatures(make_extractor):
    extractor = make_extractor([])

    messages = extractor.build_messages("单据正文")

    assert "a（string，必填）" in messages[1]["content"]
    assert "单据正文" in messages[1]["content"]


def test_prompt_keeps_json_braces(make_extractor):
    """prompt 里有 JSON 示例时，不能被当成 str.format 的占位符。"""
    extractor = make_extractor([])
    extractor.prompt["user"] = "字段：{fields}\n示例：{\"a\": \"x\"}\n正文：{text}"

    content = extractor.build_messages("正文")[1]["content"]

    assert '{"a": "x"}' in content
    assert "{fields}" not in content