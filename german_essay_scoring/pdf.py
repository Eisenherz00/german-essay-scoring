"""Reads the text layer of PDFs with pypdf."""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypdf import PdfReader


def open_pdf(path: Path) -> "PdfReader":
    """Opens a PDF with pypdf's font warnings silenced."""
    from pypdf import PdfReader  # lazy: modules that import this one load without pypdf

    # pypdf warns about fonts it would parse better with fontTools; the files carry
    # ToUnicode maps, so the text is right and the warnings only flood the terminal.
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    return PdfReader(path)


def page_texts(path: Path) -> list[str]:
    """Returns the extracted text of every page.

    Args:
        path: The PDF file.

    Returns:
        One string per page; empty for a page without a text layer.
    """
    return [page.extract_text() or "" for page in open_pdf(path).pages]


def layout_page_texts(path: Path) -> list[str]:
    """Returns the text of every page with its columns kept apart by spaces.

    Suits pages that hold a table. Text printed sideways is left out, because pypdf
    cannot place it in the layout.

    Args:
        path: The PDF file.

    Returns:
        One string per page; empty for a page without a text layer.
    """
    return [page.extract_text(extraction_mode="layout") or "" for page in open_pdf(path).pages]
