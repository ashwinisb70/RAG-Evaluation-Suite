"""PDF extraction with page metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf


@dataclass(frozen=True)
class PDFPage:
    source_document: str
    page_number: int
    text: str


def extract_pdf_pages(pdf_path: str | Path) -> list[PDFPage]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    document = pymupdf.open(str(path))
    try:
        source_document = path.as_posix()
        pages = []
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    PDFPage(
                        source_document=source_document,
                        page_number=page_number,
                        text=text,
                    )
                )
        if not pages:
            raise ValueError(f"No text could be extracted from {path}")
        return pages
    finally:
        document.close()
