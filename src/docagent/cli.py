"""命令行入口。

    python -m docagent extract samples/docs/pi-001.txt      # 抽一份，打印 JSON
    python -m docagent eval                                 # 跑评测，打印 markdown 报告
    python -m docagent eval --fail-under 0.85               # 低于阈值就退出码 1（给 CI 用）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import yaml

from .dataset import load_jsonl
from .eval import evaluate
from .extract import Extractor
from .llm import build_llm
from .parse import read_document
from .schema import Schema

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Optional[str] = None) -> dict:
    candidate = Path(path) if path else ROOT / "config" / "config.yaml"
    if not candidate.is_file():
        return {}
    return yaml.safe_load(candidate.read_text(encoding="utf-8")) or {}


def resolve(value: str) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT / path).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="docagent", description="单据字段抽取 + 字段级评测"
    )
    parser.add_argument("--config", help="配置文件，默认 config/config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--schema", help="字段定义文件")
    common.add_argument("--prompt", help="提示词文件")
    common.add_argument("--provider", choices=["ollama", "openai", "deepseek"])
    common.add_argument("--model")
    common.add_argument("--base-url")

    p_extract = sub.add_parser("extract", parents=[common], help="抽取单个文件")
    p_extract.add_argument("path", help="单据文本或 PDF 路径")
    p_extract.add_argument("--json", action="store_true", help="只输出 JSON")

    p_eval = sub.add_parser("eval", parents=[common], help="在数据集上跑评测")
    p_eval.add_argument("--dataset", help="JSONL 数据集")
    p_eval.add_argument("--out", help="把 markdown 报告写到文件")
    p_eval.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="整体 F1 低于这个值就以退出码 1 结束",
    )
    p_eval.add_argument(
        "--allow-bad-labels",
        action="store_true",
        help="标注不符合 schema 时也继续跑（默认直接报错）",
    )
    return parser


def _make(args: argparse.Namespace):
    config = load_config(args.config)
    model_cfg = dict(config.get("model") or {})
    for key, attr in (("provider", "provider"), ("model", "model"), ("base_url", "base_url")):
        value = getattr(args, attr, None)
        if value:
            model_cfg[key] = value

    defaults = config.get("defaults") or {}
    schema_path = args.schema or defaults.get("schema") or "config/schemas/invoice.json"
    prompt_path = args.prompt or config.get("prompt")

    schema = Schema.load(resolve(schema_path))
    llm = build_llm(model_cfg)
    extractor = Extractor(
        schema=schema,
        llm=llm,
        prompt_path=str(resolve(prompt_path)) if prompt_path else None,
    )
    return config, extractor, schema


def cmd_extract(args: argparse.Namespace) -> int:
    _, extractor, schema = _make(args)
    text = read_document(args.path)
    extraction = extractor.extract(text, record_id=Path(args.path).stem)

    if args.json:
        print(json.dumps(extraction.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(f"# {args.path}  （schema: {schema.name}）")
        for name, value in extraction.values.items():
            mark = " " if value is not None else "·"
            print(f"{mark} {name:16} {value}")
        if extraction.problems:
            print("\n需要人工复核：")
            for name, problems in extraction.problems.items():
                print(f"  - {name}: {'; '.join(problems)}")
        if extraction.error:
            print(f"\n抽取失败：{extraction.error}")

    return 0 if extraction.ok else 1


def cmd_eval(args: argparse.Namespace) -> int:
    config, extractor, schema = _make(args)
    defaults = config.get("defaults") or {}
    dataset_path = resolve(args.dataset or defaults.get("dataset") or "data/samples/invoices.jsonl")

    samples = load_jsonl(dataset_path)
    report = evaluate(
        samples, extractor, schema, strict_labels=not args.allow_bad_labels
    )
    markdown = report.render_markdown()
    print(markdown)

    if args.out:
        out_path = resolve(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(markdown, encoding="utf-8")
        print(f"\n报告已写入 {out_path}", file=sys.stderr)

    if args.fail_under is not None and report.overall().f1 < args.fail_under:
        print(
            f"\nF1 {report.overall().f1:.3f} 低于阈值 {args.fail_under}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = {"extract": cmd_extract, "eval": cmd_eval}[args.command]
    return handler(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())