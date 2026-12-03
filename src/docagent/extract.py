"""抽取：单据文本 → 结构化字段 → 校验。

两个刻意的设计：

1. **JSON 解析和校验是分开的。** 模型吐出什么都要先解析成 dict，再由 schema 归一化
   和校验。模型说"这个字段是 1234.5 美元"，schema 负责把它变成 ``1234.5``；
   模型漏了字段，schema 负责标记"必填缺失"，而不是让下游拿到 None 崩掉。
2. **抽取结果自带"要不要人工看"的判断。** 必填缺失、格式不对、枚举不合法，
   任何一条命中就 ``needs_review = True``。这是复核队列的入口。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schema import Schema

DEFAULT_PROMPT: Dict[str, str] = {
    "system": "你是一个单据信息抽取器。只输出 JSON，不要输出解释、不要输出 markdown 围栏。",
    "user": (
        "请从下面的单据里抽取这些字段：\n{fields}\n\n"
        "单据原文：\n---\n{text}\n---\n\n"
        "要求：\n"
        "1. 只输出一个 JSON 对象，键是字段名\n"
        "2. 原文里找不到的字段填 null，**不要猜测、不要编造**\n"
        "3. 金额只填数字，不要带货币符号或千分位\n"
        "4. 日期统一成 YYYY-MM-DD"
    ),
}


def render(template: str, **values: Any) -> str:
    """只替换已知占位符，保留 JSON 示例里的其他大括号。"""
    rendered = template or ""
    for key, value in values.items():
        rendered = rendered.replace("{" + key + "}", str(value))
    return rendered


@dataclass
class Extraction:
    """一次抽取的结果。"""

    record_id: str
    raw: Dict[str, Any]
    values: Dict[str, Any]
    problems: Dict[str, List[str]]
    raw_response: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and not self.problems

    @property
    def needs_review(self) -> bool:
        return not self.ok

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.record_id,
            "values": self.values,
            "problems": self.problems,
            "needs_review": self.needs_review,
            "error": self.error,
        }


class Extractor:
    """把一份单据文本抽成字段。"""

    def __init__(self, schema: Schema, llm, prompt_path: Optional[str] = None) -> None:
        self.schema = schema
        self.llm = llm
        self.prompt = self._load_prompt(prompt_path)

    def _load_prompt(self, prompt_path: Optional[str]) -> Dict[str, str]:
        if not prompt_path:
            return dict(DEFAULT_PROMPT)
        path = Path(prompt_path)
        if not path.is_file():
            return dict(DEFAULT_PROMPT)
        try:
            import yaml

            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception:  # noqa: BLE001 - 模板坏了就退回内置模板
            return dict(DEFAULT_PROMPT)
        return {**DEFAULT_PROMPT, **{k: v for k, v in data.items() if isinstance(v, str)}}

    def build_messages(self, text: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.prompt["system"]},
            {
                "role": "user",
                "content": render(
                    self.prompt["user"], fields=self.schema.prompt_block(), text=text
                ),
            },
        ]

    @staticmethod
    def parse_json(response: str) -> Dict[str, Any]:
        """从模型输出里抠 JSON：容忍 markdown 围栏和前后废话。"""
        if not isinstance(response, str) or not response.strip():
            raise ValueError("模型返回为空")

        text = response.strip()
        if "```" in text:
            for block in text.split("```"):
                candidate = block.strip()
                if candidate.lower().startswith("json"):
                    candidate = candidate[4:].strip()
                if candidate.startswith("{"):
                    text = candidate
                    break

        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"没有找到 JSON 对象：{response[:120]}")
        try:
            parsed = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON 解析失败：{exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("JSON 顶层必须是对象")
        return parsed

    def extract(self, text: str, record_id: str = "") -> Extraction:
        try:
            response = self.llm.chat(self.build_messages(text), temperature=0.0, max_tokens=1024)
        except Exception as exc:  # noqa: BLE001 - 单条失败不该中断整个批次
            return Extraction(
                record_id=record_id,
                raw={},
                values={name: None for name in self.schema.field_names()},
                problems={},
                error=str(exc),
            )

        try:
            raw = self.parse_json(response)
        except ValueError as exc:
            return Extraction(
                record_id=record_id,
                raw={},
                values={name: None for name in self.schema.field_names()},
                problems={},
                raw_response=response,
                error=str(exc),
            )

        result = self.schema.validate(raw)
        return Extraction(
            record_id=record_id,
            raw=raw,
            values=result.values,
            problems=result.problems,
            raw_response=response,
        )