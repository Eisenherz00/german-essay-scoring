"""Extracts essay texts from one-essay-per-file PDFs into one table (run on the server).

The layout comes from the [essays] table of the same private TOML config that
harmonise.py reads:

    [essays]
    subdir = "<folder under --root holding one folder per set>"
    file_pattern = '<regex on the file name with groups task and performance>'
    heading_pattern = '<regex for header lines to drop, e.g. the lines naming exam, task and example>'
    level_pattern = '<regex on the set folder name with group level>'

The set id is the name of the first folder below subdir. Each output row is one
essay: level, set_id, task, performance, source_file, pages, words, header_lines, text.

essays.csv, written to --out, holds the essay texts: it stays on the server.
The printed summary holds counts and file names only, so it is safe to share.

Usage:
    python scripts/extract_essays.py --config private/config.toml --root <data_dir> \\
        --ratings outputs/harmonised/ratings.csv --out outputs/essays
"""

import argparse
import csv
import re
import statistics
import sys
import tomllib
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

OUTPUT_COLUMNS = ["level", "set_id", "task", "performance", "source_file", "pages", "words",
                  "header_lines", "text"]
MAX_LISTED_FILES = 20


@dataclass(frozen=True, kw_only=True)
class EssayLayout:
    """Holds the essay file layout read from the [essays] table."""

    subdir: str
    file_pattern: re.Pattern[str]
    heading_pattern: re.Pattern[str]
    level_pattern: re.Pattern[str]


def load_layout(path: Path) -> EssayLayout:
    """Reads the [essays] table of the private config.

    Args:
        path: The TOML config.

    Returns:
        The essay layout.

    Raises:
        KeyError: If the config has no [essays] table.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))["essays"]
    return EssayLayout(subdir=raw["subdir"], file_pattern=re.compile(raw["file_pattern"]),
                       heading_pattern=re.compile(raw["heading_pattern"]),
                       level_pattern=re.compile(raw["level_pattern"]))


def pdf_pages(path: Path) -> list[str]:
    """Returns the text layer of every page of a PDF."""
    from pypdf import PdfReader  # lazy: the module imports without pypdf

    return [page.extract_text() or "" for page in PdfReader(path).pages]


def essay_text(pages: list[str], layout: EssayLayout) -> tuple[str, bool]:
    """Joins the pages, drops header lines and blank edges, and strips line ends.

    Args:
        pages: Page texts.
        layout: The essay layout.

    Returns:
        The essay text and the number of header lines dropped.
    """
    lines = [line.rstrip() for page in pages for line in page.splitlines()]
    kept = [line for line in lines if not layout.heading_pattern.match(line)]
    header_lines = len(lines) - len(kept)
    while kept and not kept[0].strip():
        kept.pop(0)
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept), header_lines


@dataclass(frozen=True, kw_only=True)
class Extraction:
    """Holds the extracted essays and the PDFs whose names did not match."""

    essays: list[dict[str, object]]
    unmatched: list[str]


def extract(root: Path, layout: EssayLayout) -> Extraction:
    """Extracts every PDF below root/subdir whose file name matches the pattern."""
    base = root / layout.subdir
    essays, unmatched = [], []
    for path in sorted(base.rglob("*.pdf")):
        relative = path.relative_to(base)
        name_match = layout.file_pattern.search(path.name)
        level_match = layout.level_pattern.search(relative.parts[0]) if len(relative.parts) > 1 else None
        if not name_match or not level_match:
            unmatched.append(str(relative))
            continue
        pages = pdf_pages(path)
        text, header_lines = essay_text(pages, layout)
        essays.append({
            "level": level_match["level"], "set_id": relative.parts[0],
            "task": int(name_match["task"]), "performance": int(name_match["performance"]),
            "source_file": str(relative), "pages": len(pages), "words": len(text.split()),
            "header_lines": header_lines, "text": text,
        })
    return Extraction(essays=essays, unmatched=unmatched)


def rated_items(path: Path) -> set[tuple[str, int, int]]:
    """Returns the (set_id, task, performance) keys that have ratings in a harmonised table."""
    with path.open(encoding="utf-8") as fh:
        return {(r["set_id"], int(r["task"]), int(r["performance"])) for r in csv.DictReader(fh)}


def summary_lines(result: Extraction, rated: set[tuple[str, int, int]] | None) -> list[str]:
    """Returns count-only summary lines, plus the names of unmatched files."""
    keys = Counter((str(e["set_id"]), int(e["task"]), int(e["performance"])) for e in result.essays)
    lines = [f"# Extracted {len(result.essays)} essays; {len(result.unmatched)} PDFs not matching the "
             f"pattern; {sum(1 for n in keys.values() if n > 1)} keys with more than one file"]
    for set_id in sorted({str(e["set_id"]) for e in result.essays}):
        group = [e for e in result.essays if e["set_id"] == set_id]
        words = sorted(int(e["words"]) for e in group)
        pages = [int(e["pages"]) for e in group]
        headers = [int(e["header_lines"]) for e in group]
        tasks = Counter(int(e["task"]) for e in group)
        lines.append(
            f"- {set_id}: essays {len(group)} (by task {dict(sorted(tasks.items()))}); "
            f"pages min/max {min(pages)}/{max(pages)}; words min/median/max "
            f"{words[0]}/{statistics.median(words):g}/{words[-1]}; "
            f"header lines dropped min/max {min(headers)}/{max(headers)}; "
            f"empty {sum(1 for w in words if w == 0)}")
    if rated is not None:
        with_ratings = sum(1 for k in keys if k in rated)
        lines.append(f"- link to ratings: essays with ratings {with_ratings}/{len(keys)}; "
                     f"rated items without an essay {len(rated - set(keys))}")
    if result.unmatched:
        lines.append("- PDFs not matching the pattern:")
        lines += [f"    {name}" for name in result.unmatched[:MAX_LISTED_FILES]]
        if len(result.unmatched) > MAX_LISTED_FILES:
            lines.append(f"    ... and {len(result.unmatched) - MAX_LISTED_FILES} more")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Extracts the essays, writes essays.csv and prints a count-only summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with an [essays] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the essays subdir")
    ap.add_argument("--ratings", type=Path, help="harmonised ratings.csv, to check the link to ratings")
    ap.add_argument("--out", type=Path, default=Path("outputs/essays"))
    args = ap.parse_args(argv)
    result = extract(args.root, load_layout(args.config))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "essays.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(result.essays)
    print("\n".join(summary_lines(result, rated_items(args.ratings) if args.ratings else None)))
    print(f"\nSaved to {args.out}/essays.csv (holds the essay texts: keep it on the server)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
