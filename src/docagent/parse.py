"""把文件读成文本。

只做"读"，不做 OCR。图片和扫描件需要 OCR，这里会明确告诉你还没做 ——
与其猜一个结果，不如在入口就停住。
"""

from __future__ import annotations

from pathlib import Path

TEXT_SUFFIXES = {".txt", ".md", ".json", ".csv", ".xml", ".html"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class UnsupportedDocument(RuntimeError):
    """这种格式现在读不了。"""


def read_document(path: str | Path) -> str:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")

    suffix = path.suffix.lower()

    if suffix in TEXT_SUFFIXES:
        return path.read_text(encoding="utf-8", errors="replace")

    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise UnsupportedDocument(
                "需要 pypdf 才能读 PDF：pip install pypdf"
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if suffix in IMAGE_SUFFIXES:
        raise UnsupportedDocument(
            f"{suffix} 是图片，需要 OCR 才能读取。当前版本没有实现 OCR —— "
            "先把单据转成文本（或用 PDF 的文字层）再跑。"
        )

    raise UnsupportedDocument(f"不支持的格式：{suffix}")