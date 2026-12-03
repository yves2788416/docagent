"""测试夹具。

所有测试都在没有 Ollama、没有网络的环境里跑：模型换成 ``ScriptedLLM``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from docagent.dataset import Sample
from docagent.schema import Field, Schema

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def invoice_schema() -> Schema:
    return Schema.load(REPO_ROOT / "config" / "schemas" / "invoice.json")


@pytest.fixture
def tiny_schema() -> Schema:
    """两个字段的最小 schema：一个必填字符串，一个可选数字。"""
    return Schema(
        name="tiny",
        fields=[Field("a", required=True), Field("b", type="number")],
    )


@pytest.fixture
def make_extractor(tiny_schema):
    from docagent.extract import Extractor
    from docagent.llm import ScriptedLLM

    def _make(responses, schema=None):
        return Extractor(schema=schema or tiny_schema, llm=ScriptedLLM(list(responses)))

    return _make


@pytest.fixture
def tiny_samples():
    return [
        Sample(id="s1", text="单据一", gold={"a": "x", "b": 1.5}),
        Sample(id="s2", text="单据二", gold={"a": "y", "b": 2.0}),
        Sample(id="s3", text="单据三", gold={"a": "x", "b": None}),
    ]