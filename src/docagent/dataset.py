"""数据集：一行一个样本的 JSONL。

格式（一行一条）：

    {"id": "inv-001", "text": "……单据全文……", "gold": {"invoice_no": "PI-2026-001", …}}

为什么用 JSONL 而不是 CSV/Excel：一条样本可能很长（整张单据的文本），
JSONL 天然支持多行文本、嵌套字段，diff 也可读。标注同学用任何编辑器都能改。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List


@dataclass
class Sample:
    id: str
    text: str
    gold: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        data = {"id": self.id, "text": self.text, "gold": self.gold}
        if self.source:
            data["source"] = self.source
        if self.meta:
            data["meta"] = self.meta
        return data


def load_jsonl(path: str | Path) -> List[Sample]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"数据集不存在：{path}")

    samples: List[Sample] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} 第 {lineno} 行不是合法 JSON：{exc}") from exc

        if "id" not in item or "text" not in item:
            raise ValueError(f"{path} 第 {lineno} 行缺少 id 或 text")
        samples.append(
            Sample(
                id=str(item["id"]),
                text=item["text"],
                gold=item.get("gold") or {},
                source=item.get("source", ""),
                meta=item.get("meta") or {},
            )
        )

    if not samples:
        raise ValueError(f"{path} 里没有任何样本")
    return samples


def save_jsonl(path: str | Path, samples: Iterable[Sample]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count