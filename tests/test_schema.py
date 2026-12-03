"""schema：归一化和校验是评测准不准的前提。"""

from __future__ import annotations

import pytest

from docagent.schema import Field, Schema


def test_number_strips_symbols_and_thousands():
    field = Field("total", type="number")
    assert field.normalize("USD 18,450.00") == 18450.0
    assert field.normalize("¥1,234") == 1234.0
    assert field.normalize(16000) == 16000.0
    assert field.normalize("") is None


def test_number_with_decimal_comma():
    field = Field("total", type="number")
    assert field.normalize("1,5") == 1.5


def test_date_normalizes_common_separators():
    field = Field("d", type="date")
    assert field.normalize("2026/1/9") == "2026-01-09"
    assert field.normalize("2026.04.02") == "2026-04-02"
    assert field.normalize("2026-03-04") == "2026-03-04"


def test_date_refuses_unknown_format():
    """"2026年1月9日" 解析不了就返回 None —— 宁可漏，不要猜。"""
    field = Field("d", type="date")
    assert field.normalize("2026年1月9日") is None


def test_enum_is_case_insensitive():
    field = Field("c", type="enum", values=["USD", "CNY"])
    assert field.normalize("usd") == "USD"
    # 不在枚举里的值原样保留，交给 validate 报错
    assert field.normalize("RMB") == "RMB"
    assert field.validate("RMB")


def test_required_missing_is_reported():
    field = Field("a", required=True)
    assert field.validate(None) == ["必填字段缺失"]


def test_pattern_mismatch():
    field = Field("no", pattern="^[A-Z]{2}-\\d{3}$")
    assert field.validate("PI-001") == []
    assert field.validate("pi001")


def test_schema_validate_returns_clean_values(invoice_schema):
    result = invoice_schema.validate(
        {
            "invoice_no": "PI-2026-0031",
            "issue_date": "2026/3/4",
            "seller": "重庆远达贸易有限公司",
            "buyer": "Global Parts LLC",
            "currency": "usd",
            "total_amount": "USD 18,450.00",
        }
    )

    assert result.ok
    assert result.values["issue_date"] == "2026-03-04"
    assert result.values["currency"] == "USD"
    assert result.values["total_amount"] == 18450.0


def test_schema_flags_missing_required_fields(invoice_schema):
    result = invoice_schema.validate({"invoice_no": "PI-2026-0031"})

    assert not result.ok
    assert result.needs_review
    assert "seller" in result.problems


def test_prompt_block_lists_type_and_required(invoice_schema):
    block = invoice_schema.prompt_block()

    assert "invoice_no（string，必填）" in block
    assert "incoterm（enum，可选）" in block
    assert "USD/EUR/CNY/JPY" in block


def test_empty_schema_file_is_rejected(tmp_path):
    path = tmp_path / "empty.json"
    path.write_text('{"name": "x", "fields": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="没有任何字段"):
        Schema.load(path)