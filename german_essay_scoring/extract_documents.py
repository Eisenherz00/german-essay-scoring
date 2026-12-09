"""Extracts the full text of reference documents (e.g. rating-criteria sheets) into one table.

Run on the server. The files come from the [documents] table of the private TOML
config; see `german_essay_scoring.config.load_documents` for its keys.

Each output row is one file, with the fields of `Document`. The text keeps a table's
columns apart by spaces; dropped_chars counts the characters lost that way, e.g. labels
printed sideways. Files of the same kind with exactly the same text share a text_group
letter, so duplicates across sets show up without showing the text.

documents.csv, written to --out, holds the document texts: it stays on the server.
The printed summary holds counts only, so it is safe to share.

Usage:
    python -m german_essay_scoring.extract_documents --config private/config.toml --root <data_dir> \\
        --out outputs/documents
"""

import argparse
import string
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from german_essay_scoring.config import DocumentFile, load_config, require
from german_essay_scoring.pdf import layout_page_texts, page_texts
from german_essay_scoring.tables import columns_of, write_records


@dataclass(frozen=True, kw_only=True)
class Document:
    """Holds one extracted document; its fields are the columns of documents.csv."""

    kind: str
    set_id: str
    source_file: str
    pages: int
    empty_pages: int
    words: int
    dropped_chars: int
    text_group: str  # set by group_letters
    text: str


OUTPUT_COLUMNS = columns_of(Document)


def normalised(text: str) -> str:
    """Returns text with all whitespace runs as single spaces, for comparing documents."""
    return " ".join(text.split())


def dropped_chars(plain: str, table: str) -> int:
    """Returns how many non-space characters of the plain reading the table reading lacks."""
    missing = Counter("".join(plain.split())) - Counter("".join(table.split()))
    return missing.total()


def table_text(pages: list[str]) -> str:
    """Joins pages, dropping blank edge lines but keeping the indent that aligns the columns."""
    lines = [line.rstrip() for page in pages for line in page.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def read_document(path: Path, doc: DocumentFile) -> Document:
    """Reads one document as a table, without its text group."""
    pages = layout_page_texts(path)
    text = table_text(pages)
    return Document(kind=doc.kind, set_id=doc.set_id, source_file=f"{doc.set_id}/{doc.path}",
                    pages=len(pages), empty_pages=sum(1 for p in pages if not p.strip()),
                    words=len(text.split()), dropped_chars=dropped_chars("\n".join(page_texts(path)), text),
                    text_group="", text=text)


def group_letters(documents: list[Document]) -> list[Document]:
    """Returns the documents with text_group set: one letter per kind and normalised text."""
    seen: dict[tuple[str, str], str] = {}
    grouped = []
    for doc in documents:
        key = (doc.kind, normalised(doc.text))
        if key not in seen:
            used = sum(1 for kind, _ in seen if kind == doc.kind)
            seen[key] = string.ascii_uppercase[used % 26] + ("" if used < 26 else str(used // 26))
        grouped.append(replace(doc, text_group=seen[key]))
    return grouped


def summary_lines(documents: list[Document], missing: list[DocumentFile]) -> list[str]:
    """Returns one count-only line per file and per missing file."""
    lines = [f"- {d.kind} {d.set_id}: pages {d.pages} (empty {d.empty_pages}); words {d.words}; "
             f"characters dropped {d.dropped_chars}; text group {d.text_group}" for d in documents]
    return lines + [f"- {m.kind} {m.set_id}: file not found" for m in missing]


def main(argv: Sequence[str] | None = None) -> int:
    """Extracts every configured document, writes documents.csv and prints counts.

    Returns:
        1 if a configured document was not found, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with a [documents] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the documents subdir")
    ap.add_argument("--out", type=Path, default=Path("outputs/documents"))
    args = ap.parse_args(argv)
    layout = require(load_config(args.config).documents, "[documents] table")
    documents: list[Document] = []
    missing: list[DocumentFile] = []
    for doc in layout.files:
        path = args.root / layout.subdir / doc.set_id / doc.path
        if path.is_file():
            documents.append(read_document(path, doc))
        else:
            missing.append(doc)
    documents = group_letters(documents)
    args.out.mkdir(parents=True, exist_ok=True)
    write_records(args.out / "documents.csv", documents, OUTPUT_COLUMNS)
    print(f"# Extracted {len(documents)} of {len(layout.files)} documents")
    print("\n".join(summary_lines(documents, missing)))
    print(f"\nSaved to {args.out}/documents.csv (holds the document texts: keep it on the server)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
