"""Extracts the full text of reference documents (e.g. rating-criteria sheets) into one table.

Run on the server. The files come from the [documents] table of the private TOML config:

    [documents]
    subdir = "<folder under --root holding one folder per set>"

    [[documents.files]]
    kind = "<document kind, e.g. criteria>"
    set_id = "<set folder name>"
    path = "<file name inside the set folder>"

Each output row is one file: kind, set_id, source_file, pages, empty_pages, words,
dropped_chars, text_group, text. The text keeps a table's columns apart by spaces;
dropped_chars counts the characters lost that way, e.g. labels printed sideways. Files of the same kind with exactly the same text share a
text_group letter, so duplicates across sets show up without showing the text.

documents.csv, written to --out, holds the document texts: it stays on the server.
The printed summary holds counts only, so it is safe to share.

Usage:
    python scripts/extract_documents.py --config private/config.toml --root <data_dir> --out outputs/documents
"""

import argparse
import csv
import string
import sys
import tomllib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from show_pdf import layout_page_texts, page_texts

OUTPUT_COLUMNS = ["kind", "set_id", "source_file", "pages", "empty_pages", "words",
                  "dropped_chars", "text_group", "text"]


@dataclass(frozen=True, kw_only=True)
class DocumentFile:
    """Names one configured document."""

    kind: str
    set_id: str
    path: str


def load_files(path: Path) -> tuple[str, tuple[DocumentFile, ...]]:
    """Reads the [documents] table: the subdir and the configured files.

    Raises:
        KeyError: If the config has no [documents] table.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))["documents"]
    files = tuple(DocumentFile(kind=f["kind"], set_id=f["set_id"], path=f["path"]) for f in raw["files"])
    return raw["subdir"], files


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


def group_letters(rows: list[dict[str, object]]) -> None:
    """Sets text_group: the same letter for rows of one kind with the same normalised text."""
    seen: dict[tuple[str, str], str] = {}
    for row in rows:
        key = (str(row["kind"]), normalised(str(row["text"])))
        if key not in seen:
            used = sum(1 for kind, _ in seen if kind == key[0])
            seen[key] = string.ascii_uppercase[used % 26] + ("" if used < 26 else str(used // 26))
        row["text_group"] = seen[key]


def summary_lines(rows: list[dict[str, object]], missing: list[DocumentFile]) -> list[str]:
    """Returns one count-only line per file and per missing file."""
    lines = [f"- {r['kind']} {r['set_id']}: pages {r['pages']} (empty {r['empty_pages']}); "
             f"words {r['words']}; characters dropped {r['dropped_chars']}; text group {r['text_group']}" for r in rows]
    return lines + [f"- {m.kind} {m.set_id}: file not found" for m in missing]


def main(argv: Sequence[str] | None = None) -> int:
    """Extracts every configured document, writes documents.csv and prints counts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with a [documents] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the documents subdir")
    ap.add_argument("--out", type=Path, default=Path("outputs/documents"))
    args = ap.parse_args(argv)
    subdir, files = load_files(args.config)
    rows: list[dict[str, object]] = []
    missing: list[DocumentFile] = []
    for doc in files:
        path = args.root / subdir / doc.set_id / doc.path
        if not path.is_file():
            missing.append(doc)
            continue
        pages = layout_page_texts(path)
        text = table_text(pages)
        rows.append({"kind": doc.kind, "set_id": doc.set_id, "source_file": f"{doc.set_id}/{doc.path}",
                     "pages": len(pages), "empty_pages": sum(1 for p in pages if not p.strip()),
                     "words": len(text.split()),
                     "dropped_chars": dropped_chars("\n".join(page_texts(path)), text), "text": text})
    group_letters(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "documents.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"# Extracted {len(rows)} of {len(files)} documents")
    print("\n".join(summary_lines(rows, missing)))
    print(f"\nSaved to {args.out}/documents.csv (holds the document texts: keep it on the server)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
