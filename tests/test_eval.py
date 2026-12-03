"""评测台：指标算得对不对，比模型抽得准不准更重要。"""

from __future__ import annotations

import pytest

from docagent.dataset import Sample
from docagent.eval import evaluate


def test_field_metrics_and_failure_types(make_extractor, tiny_samples, tiny_schema):
    extractor = make_extractor(
        [
            '{"a": "x", "b": 1.5}',   # s1 全对
            '{"a": "z", "b": null}',  # s2 a 错值、b 漏抽
            '{"a": "x", "b": 9.9}',   # s3 a 对、b 幻觉（gold 是空的）
        ]
    )

    report = evaluate(tiny_samples, extractor, tiny_schema)

    field_a = report.fields["a"]
    assert (field_a.correct, field_a.wrong, field_a.missing) == (2, 1, 0)
    assert field_a.precision == pytest.approx(2 / 3)
    assert field_a.recall == pytest.approx(2 / 3)  # 三条样本都有标注 a，抽对两条

    field_b = report.fields["b"]
    assert (field_b.correct, field_b.missing, field_b.wrong) == (1, 1, 1)
    assert field_b.precision == pytest.approx(0.5)
    assert field_b.recall == pytest.approx(0.5)

    reasons = sorted(failure.reason for failure in report.failures)
    assert reasons == ["幻觉", "漏抽", "错值"]


def test_overall_and_doc_level(make_extractor, tiny_samples, tiny_schema):
    extractor = make_extractor(
        ['{"a": "x", "b": 1.5}', '{"a": "z", "b": null}', '{"a": "x", "b": 9.9}']
    )

    report = evaluate(tiny_samples, extractor, tiny_schema)
    overall = report.overall()

    assert (overall.correct, overall.wrong, overall.missing) == (3, 2, 1)
    assert overall.precision == pytest.approx(0.6)
    assert overall.recall == pytest.approx(0.6)
    assert overall.f1 == pytest.approx(0.6)
    # 只有 s1 三个字段全对
    assert report.exact_docs == 1
    assert report.doc_accuracy == pytest.approx(1 / 3)


def test_numeric_tolerance(make_extractor, tiny_schema):
    """1.5000001 和 1.5 应该算同一个数，否则浮点误差会污染指标。"""
    samples = [Sample(id="s", text="t", gold={"a": "x", "b": 1.5})]
    extractor = make_extractor(['{"a": "x", "b": 1.5000001}'])

    report = evaluate(samples, extractor, tiny_schema)

    assert report.fields["b"].correct == 1


def test_strict_labels_reject_bad_annotation(make_extractor, tiny_schema):
    samples = [Sample(id="bad", text="t", gold={"a": None})]
    extractor = make_extractor(['{"a": "x"}'])

    with pytest.raises(ValueError, match="标注不符合 schema"):
        evaluate(samples, extractor, tiny_schema)


def test_bad_labels_can_be_ignored_explicitly(make_extractor, tiny_schema):
    samples = [Sample(id="bad", text="t", gold={"a": None})]
    extractor = make_extractor(['{"a": "x"}'])

    report = evaluate(samples, extractor, tiny_schema, strict_labels=False)

    assert report.n_docs == 1


def test_synthetic_dataset_is_flagged(make_extractor, tiny_schema):
    samples = [
        Sample(id="s", text="t", gold={"a": "x"}, meta={"synthetic": True}),
    ]
    extractor = make_extractor(['{"a": "x"}'])

    report = evaluate(samples, extractor, tiny_schema)
    markdown = report.render_markdown()

    assert report.synthetic is True
    assert "合成样本" in markdown


def test_markdown_report_has_field_table(make_extractor, tiny_samples, tiny_schema):
    extractor = make_extractor(
        ['{"a": "x", "b": 1.5}', '{"a": "y", "b": 2.0}', '{"a": "x", "b": null}']
    )

    report = evaluate(tiny_samples, extractor, tiny_schema)
    markdown = report.render_markdown()

    assert "字段级指标" in markdown
    assert "| a |" in markdown
    assert "**整体**" in markdown
    assert "全字段一次通过" in markdown


def test_extraction_errors_are_listed(make_extractor, tiny_schema):
    samples = [Sample(id="s", text="t", gold={"a": "x"})]
    extractor = make_extractor(["完全不是 JSON"])

    report = evaluate(samples, extractor, tiny_schema)

    assert report.errors and report.errors[0]["id"] == "s"
    assert "抽取失败" in report.render_markdown()