"""评测台：字段级 precision / recall / F1 + 错误归因。

为什么不用"整段文本相似度"：单据处理的验收标准是"这个字段对不对"，不是
"读起来像不像"。只有字段级指标才能回答客户真正的三个问题：

- 哪个字段最容易错？（→ 加规则、加提示词、加人工复核）
- 错的是漏抽还是幻觉？（→ 两种完全不同的修法）
- 全字段一次通过的比例是多少？（→ 决定要不要上人工复核，以及几个人）

这个文件是整个项目里最该被认真对待的部分。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .extract import Extraction, Extractor
from .schema import Schema


@dataclass
class FieldScore:
    name: str
    correct: int = 0
    wrong: int = 0
    missing: int = 0
    gold_present: int = 0
    predicted_present: int = 0

    @property
    def precision(self) -> float:
        denominator = self.correct + self.wrong
        return self.correct / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        return self.correct / self.gold_present if self.gold_present else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    def accuracy(self, n_docs: int) -> float:
        return self.correct / n_docs if n_docs else 0.0


@dataclass
class Failure:
    sample_id: str
    field: str
    gold: Any
    predicted: Any
    reason: str  # 漏抽 / 错值 / 幻觉


@dataclass
class EvalReport:
    schema_name: str
    n_docs: int
    fields: Dict[str, FieldScore] = field(default_factory=dict)
    failures: List[Failure] = field(default_factory=list)
    errors: List[Dict[str, str]] = field(default_factory=list)
    exact_docs: int = 0
    review_docs: int = 0
    elapsed_seconds: float = 0.0
    model: str = ""
    synthetic: bool = False

    @property
    def doc_accuracy(self) -> float:
        return self.exact_docs / self.n_docs if self.n_docs else 0.0

    @property
    def review_rate(self) -> float:
        return self.review_docs / self.n_docs if self.n_docs else 0.0

    @property
    def avg_seconds(self) -> float:
        return self.elapsed_seconds / self.n_docs if self.n_docs else 0.0

    def overall(self) -> FieldScore:
        total = FieldScore(name="OVERALL")
        for score in self.fields.values():
            total.correct += score.correct
            total.wrong += score.wrong
            total.missing += score.missing
            total.gold_present += score.gold_present
            total.predicted_present += score.predicted_present
        return total

    def worst_fields(self, limit: int = 3) -> List[FieldScore]:
        return sorted(self.fields.values(), key=lambda s: s.f1)[:limit]

    def render_markdown(self, max_failures: int = 10) -> str:
        overall = self.overall()
        lines: List[str] = []
        lines.append(f"# 抽取评测报告：{self.schema_name}")
        lines.append("")
        if self.synthetic:
            lines.append(
                "> ⚠️ 本报告基于**合成样本**，只能证明评测台本身能跑通，"
                "不代表真实单据上的效果。"
            )
            lines.append("")
        lines.append(f"- 样本数：{self.n_docs}")
        lines.append(f"- 模型：{self.model or '未记录'}")
        lines.append(f"- 全字段一次通过：{self.exact_docs}/{self.n_docs}（{self.doc_accuracy:.1%}）")
        lines.append(f"- 需要人工复核：{self.review_docs}/{self.n_docs}（{self.review_rate:.1%}）")
        lines.append(f"- 平均耗时：{self.avg_seconds:.2f}s / 份")
        lines.append(f"- 抽取失败（模型或解析）：{len(self.errors)} 份")
        lines.append("")
        lines.append("## 字段级指标")
        lines.append("")
        lines.append("| 字段 | precision | recall | F1 | 漏抽 | 错值 |")
        lines.append("|---|---|---|---|---|---|")
        for score in self.fields.values():
            lines.append(
                f"| {score.name} | {score.precision:.2f} | {score.recall:.2f} | "
                f"{score.f1:.2f} | {score.missing} | {score.wrong} |"
            )
        lines.append(
            f"| **整体** | **{overall.precision:.2f}** | **{overall.recall:.2f}** | "
            f"**{overall.f1:.2f}** | **{overall.missing}** | **{overall.wrong}** |"
        )
        lines.append("")

        worst = self.worst_fields()
        if worst:
            lines.append("## 最该先修的字段")
            lines.append("")
            for score in worst:
                lines.append(
                    f"- `{score.name}`：F1 {score.f1:.2f}"
                    f"（漏抽 {score.missing}，错值 {score.wrong}）"
                )
            lines.append("")

        if self.failures:
            lines.append(f"## 错误样例（前 {min(max_failures, len(self.failures))} 条）")
            lines.append("")
            lines.append("| 样本 | 字段 | 标注 | 抽取 | 类型 |")
            lines.append("|---|---|---|---|---|")
            for item in self.failures[:max_failures]:
                lines.append(
                    f"| {item.sample_id} | {item.field} | {item.gold!r} | "
                    f"{item.predicted!r} | {item.reason} |"
                )
            lines.append("")

        if self.errors:
            lines.append("## 抽取失败的样本")
            lines.append("")
            for item in self.errors[:max_failures]:
                lines.append(f"- {item['id']}：{item['error']}")
            lines.append("")

        return "\n".join(lines)


def evaluate(
    samples: Sequence[Any],
    extractor: Extractor,
    schema: Schema,
    strict_labels: bool = True,
) -> EvalReport:
    """跑一遍评测。

    ``strict_labels=True`` 时，如果标注本身不符合 schema（比如日期写成了
    "2026年1月5日"），直接报错而不是悄悄算成"模型抽错了" —— 标注错了比模型错了
    更难查，必须挡在入口。
    """
    if strict_labels:
        bad: List[str] = []
        for sample in samples:
            result = schema.validate(sample.gold)
            for name, problems in result.problems.items():
                if not _is_missing_required_only(name, problems, result, schema):
                    bad.append(f"{sample.id}.{name}: {'; '.join(problems)}")
        if bad:
            preview = "\n".join(bad[:10])
            raise ValueError(
                f"标注不符合 schema，共 {len(bad)} 处问题（先修标注再评测）：\n{preview}"
            )

    report = EvalReport(
        schema_name=schema.name,
        n_docs=len(samples),
        fields={name: FieldScore(name=name) for name in schema.field_names()},
        model=getattr(extractor.llm, "name", "") + ":" + getattr(extractor.llm, "model", ""),
        synthetic=all(bool(getattr(sample, "meta", {}).get("synthetic")) for sample in samples),
    )

    started = time.perf_counter()
    for sample in samples:
        extraction: Extraction = extractor.extract(sample.text, sample.id)
        if extraction.error:
            report.errors.append({"id": sample.id, "error": extraction.error})

        gold_values = schema.validate(sample.gold).values
        doc_exact = True
        if extraction.needs_review:
            report.review_docs += 1

        for name in schema.field_names():
            score = report.fields[name]
            gold = gold_values.get(name)
            predicted = extraction.values.get(name)

            if gold is not None:
                score.gold_present += 1
            if predicted is not None:
                score.predicted_present += 1

            if gold is not None and predicted is not None:
                if _same(gold, predicted):
                    score.correct += 1
                else:
                    score.wrong += 1
                    doc_exact = False
                    report.failures.append(
                        Failure(sample.id, name, gold, predicted, "错值")
                    )
            elif gold is not None and predicted is None:
                score.missing += 1
                doc_exact = False
                report.failures.append(
                    Failure(sample.id, name, gold, predicted, "漏抽")
                )
            elif gold is None and predicted is not None:
                score.wrong += 1
                doc_exact = False
                report.failures.append(
                    Failure(sample.id, name, gold, predicted, "幻觉")
                )

        if doc_exact:
            report.exact_docs += 1

    report.elapsed_seconds = time.perf_counter() - started
    return report


def _same(left: Any, right: Any) -> bool:
    """数字比较容忍浮点误差，其余按相等比。"""
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) < 1e-6
    return left == right


def _is_missing_required_only(
    name: str, problems: List[str], result: Any, schema: Schema
) -> bool:
    """可选字段为空不算标注错误。"""
    item = schema.get(name)
    if item is None or item.required:
        return False
    return all("必填" in problem for problem in problems)