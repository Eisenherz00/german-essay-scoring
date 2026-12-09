"""Prints the text layer of a PDF page by page, for a person to read in their own terminal.

The output is the document's full text: read it yourself, never paste it into an AI
tool or any other external service.

Usage:
    python scripts/show_pdf.py <file.pdf> | less
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pypdf import PdfReader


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


def open_pdf(path: Path) -> "PdfReader":
    """Opens a PDF with pypdf's font warnings silenced."""
    from pypdf import PdfReader  # lazy: the module imports without pypdf

    # pypdf warns about fonts it would parse better with fontTools; the files carry
    # ToUnicode maps, so the text is right and the warnings only flood the terminal.
    logging.getLogger("pypdf").setLevel(logging.ERROR)

    return PdfReader(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Prints each page with a marker line giving its number and character count."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdf", type=Path)
    args = ap.parse_args(argv)
    pages = page_texts(args.pdf)
    for number, text in enumerate(pages, start=1):
        print(f"===== page {number} / {len(pages)} ({len(text)} chars) =====")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
