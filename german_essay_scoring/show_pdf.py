"""Prints the text layer of a PDF page by page, for a person to read in their own terminal.

The output is the document's full text: read it yourself, never paste it into an AI
tool or any other external service.

Usage:
    python -m german_essay_scoring.show_pdf <file.pdf> | less
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from german_essay_scoring.pdf import page_texts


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
