"""docagent：单据字段抽取 + 字段级评测。

这个包的核心不是"调用大模型抽字段"，而是**评测**：
字段级 precision / recall / F1、错误归因、以及"要不要人工复核"的判断。
"""

from .dataset import Sample, load_jsonl, save_jsonl
from .eval import EvalReport, FieldScore, evaluate
from .extract import Extraction, Extractor
from .schema import Field, Schema

__version__ = "0.1.0"
__all__ = [
    "Sample",
    "load_jsonl",
    "save_jsonl",
    "EvalReport",
    "FieldScore",
    "evaluate",
    "Extraction",
    "Extractor",
    "Field",
    "Schema",
]