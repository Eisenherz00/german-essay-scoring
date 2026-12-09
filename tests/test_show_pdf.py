"""Tests for german_essay_scoring.show_pdf."""

import contextlib
import io
from pathlib import Path

from pypdf import PdfWriter

from german_essay_scoring import show_pdf


def test_blank_pages_print_markers_with_zero_chars(tmp_path: Path) -> None:
    """Prints one marker per page and reports a page without text as 0 chars."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.add_blank_page(width=200, height=200)
    pdf = tmp_path / "blank.pdf"
    with pdf.open("wb") as fh:
        writer.write(fh)
    printed = io.StringIO()

    with contextlib.redirect_stdout(printed):
        show_pdf.main([str(pdf)])

    markers = [line for line in printed.getvalue().splitlines() if line.startswith("=====")]
    assert markers == ["===== page 1 / 2 (0 chars) =====", "===== page 2 / 2 (0 chars) ====="]
