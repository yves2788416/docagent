"""字段 schema：定义"要抽什么、怎么校验、怎么比较"。

一份单据能不能自动处理，取决于字段定义有多严。这里的三个职责：

- ``normalize``：把"1,234.50 美元"和"1234.5"归一成同一个值，否则评测全是假阳性
- ``validate``：必填、类型、正则、枚举，逐个检查并给出人话理由
- ``prompt_block``：把字段说明渲染给模型，包含类型和示例格式

评测和抽取共用同一份 schema —— 这是刻意的：**用来告诉模型要抽什么的东西，
也必须用来判断它抽得对不对**，否则两边会慢慢漂移。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

SUPPORTED_TYPES = {"string", "number", "date", "enum"}


def _normalize_number(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    text = re.sub(r"[^\d.,\-]", "", text)  # 去掉 $ ¥ 元 之类的符号
    if not text:
        return None
    if "," in text and "." in text:
        text = text.replace(",", "")  # 1,234.50 → 1234.50
    elif "," in text:
        # 1,234 视为千分位；1,5 视为小数点
        parts = text.split(",")
        text = "".join(parts) if len(parts) > 1 and len(parts[-1]) == 3 else text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def _normalize_date(value: Any) -> Optional[str]:
    if value is None or value == "":
        return None
    text = str(value).strip()
    match = re.match(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$", text)
    if match:
        year, month, day = match.groups()
        return f"{int(year):04d}-{int(month):02d}-{int(day):02d}"
    return None


@dataclass
class Field:
    """一个待抽取字段。"""

    name: str
    type: str = "string"
    required: bool = False
    description: str = ""
    pattern: Optional[str] = None
    values: Optional[List[str]] = field(default=None)

    def __post_init__(self) -> None:
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(f"字段 {self.name} 的类型 {self.type} 不支持，可选：{SUPPORTED_TYPES}")

    def normalize(self, value: Any) -> Any:
        """归一化：不同类型走不同规则，解析不了就返回 None。"""
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None

        if self.type == "number":
            return _normalize_number(value)
        if self.type == "date":
            return _normalize_date(value)
        if self.type == "enum":
            text = str(value).strip()
            if self.values:
                for candidate in self.values:
                    if text.lower() == candidate.lower():
                        return candidate
            return text or None
        return str(value).strip() or None

    def validate(self, value: Any) -> List[str]:
        """返回问题列表，空列表表示没问题。"""
        problems: List[str] = []
        if value is None:
            if self.required:
                problems.append("必填字段缺失")
            return problems

        if self.type == "string":
            if self.pattern and not re.search(self.pattern, str(value)):
                problems.append(f"不匹配格式 {self.pattern}")
        elif self.type == "number":
            if not isinstance(value, (int, float)):
                problems.append("不是数字")
        elif self.type == "date":
            if not re.match(r"^\d{4}-\d{2}-\d{2}$", str(value)):
                problems.append("不是 YYYY-MM-DD")
        elif self.type == "enum":
            if self.values and value not in self.values:
                problems.append(f"不在可选值 {self.values} 内")
        return problems

    def prompt_line(self) -> str:
        bits = [f"- {self.name}（{self.type}{'，必填' if self.required else '，可选'}）"]
        if self.description:
            bits.append(f"：{self.description}")
        if self.values:
            bits.append(f" 可选值：{'/'.join(self.values)}")
        if self.pattern:
            bits.append(f" 格式：{self.pattern}")
        return "".join(bits)


@dataclass
class ValidationResult:
    values: Dict[str, Any]
    problems: Dict[str, List[str]]

    @property
    def ok(self) -> bool:
        return not any(self.problems.values())

    @property
    def needs_review(self) -> bool:
        return not self.ok


@dataclass
class Schema:
    """一份单据的字段定义。"""

    name: str
    fields: List[Field]
    description: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "Schema":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = [
            Field(
                name=item["name"],
                type=item.get("type", "string"),
                required=bool(item.get("required", False)),
                description=item.get("description", ""),
                pattern=item.get("pattern"),
                values=item.get("values"),
            )
            for item in data.get("fields", [])
        ]
        if not fields:
            raise ValueError(f"schema {path} 里没有任何字段")
        return cls(name=data.get("name", Path(path).stem), fields=fields, description=data.get("description", ""))

    def field_names(self) -> List[str]:
        return [item.name for item in self.fields]

    def get(self, name: str) -> Optional[Field]:
        for item in self.fields:
            if item.name == name:
                return item
        return None

    def prompt_block(self) -> str:
        """渲染给模型的字段清单。"""
        lines = [item.prompt_line() for item in self.fields]
        return "\n".join(lines)

    def validate(self, record: Dict[str, Any]) -> ValidationResult:
        """归一化 + 校验，返回干净的值和问题清单。"""
        values: Dict[str, Any] = {}
        problems: Dict[str, List[str]] = {}

        for item in self.fields:
            normalized = item.normalize(record.get(item.name))
            values[item.name] = normalized
            found = item.validate(normalized)
            if found:
                problems[item.name] = found

        return ValidationResult(values=values, problems=problems)