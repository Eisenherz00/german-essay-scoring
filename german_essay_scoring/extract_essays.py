"""Extracts essay texts from one-essay-per-file PDFs into one table (run on the server).

The layout comes from the [essays] table of the private TOML config; see
`german_essay_scoring.config.load_essays` for its keys. The set id is the name of the
first folder below the essays subdir. Each output row is one essay, with the fields of `Essay`.

essays.csv, written to --out, holds the essay texts: it stays on the server.
The printed summary holds counts and file names only, so it is safe to share.

Usage:
    python -m german_essay_scoring.extract_essays --config private/config.toml --root <data_dir> \\
        --ratings outputs/harmonised/ratings.csv --out outputs/essays
"""

import argparse
import statistics
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from german_essay_scoring.config import EssayLayout, load_config, require
from german_essay_scoring.pdf import page_texts
from german_essay_scoring.tables import ItemKey, columns_of, rated_items, write_records

MAX_LISTED_FILES = 20


@dataclass(frozen=True, kw_only=True)
class Essay:
    """Holds one extracted essay; its fields are the columns of essays.csv."""

    level: str
    set_id: str
    task: int
    performance: int
    source_file: str
    pages: int
    words: int
    header_lines: int
    text: str

    @property
    def key(self) -> ItemKey:
        """Returns the (set_id, task, performance) key that links the essay to its ratings."""
        return (self.set_id, self.task, self.performance)


OUTPUT_COLUMNS = columns_of(Essay)


def essay_text(pages: list[str], layout: EssayLayout) -> tuple[str, int]:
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

    essays: list[Essay]
    unmatched: list[str]

    @property
    def duplicate_keys(self) -> int:
        """Returns how many essay keys more than one file gives."""
        return sum(1 for n in Counter(e.key for e in self.essays).values() if n > 1)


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
        pages = page_texts(path)
        text, header_lines = essay_text(pages, layout)
        essays.append(Essay(
            level=level_match["level"], set_id=relative.parts[0],
            task=int(name_match["task"]), performance=int(name_match["performance"]),
            source_file=str(relative), pages=len(pages), words=len(text.split()),
            header_lines=header_lines, text=text,
        ))
    return Extraction(essays=essays, unmatched=unmatched)


def summary_lines(result: Extraction, rated: set[ItemKey] | None) -> list[str]:
    """Returns count-only summary lines, plus the names of unmatched files."""
    lines = [(f"# Extracted {len(result.essays)} essays; {len(result.unmatched)} PDFs not matching the "
              f"pattern; {result.duplicate_keys} keys with more than one file")]
    for set_id in sorted({e.set_id for e in result.essays}):
        group = [e for e in result.essays if e.set_id == set_id]
        words = sorted(e.words for e in group)
        pages = [e.pages for e in group]
        headers = [e.header_lines for e in group]
        tasks = Counter(e.task for e in group)
        lines.append(
            f"- {set_id}: essays {len(group)} (by task {dict(sorted(tasks.items()))}); "
            f"pages min/max {min(pages)}/{max(pages)}; words min/median/max "
            f"{words[0]}/{statistics.median(words):g}/{words[-1]}; "
            f"header lines dropped min/max {min(headers)}/{max(headers)}; "
            f"empty {sum(1 for w in words if w == 0)}")
    if rated is not None:
        keys = {e.key for e in result.essays}
        lines.append(f"- link to ratings: essays with ratings {len(keys & rated)}/{len(keys)}; "
                     f"rated items without an essay {len(rated - keys)}")
    if result.unmatched:
        lines.append("- PDFs not matching the pattern:")
        lines += [f"    {name}" for name in result.unmatched[:MAX_LISTED_FILES]]
        if len(result.unmatched) > MAX_LISTED_FILES:
            lines.append(f"    ... and {len(result.unmatched) - MAX_LISTED_FILES} more")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Extracts the essays, writes essays.csv and prints a count-only summary.

    Returns:
        1 if a PDF did not match the pattern or two files gave the same essay, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with an [essays] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the essays subdir")
    ap.add_argument("--ratings", type=Path, help="harmonised ratings.csv, to check the link to ratings")
    ap.add_argument("--out", type=Path, default=Path("outputs/essays"))
    args = ap.parse_args(argv)
    result = extract(args.root, require(load_config(args.config).essays, "[essays] table"))
    args.out.mkdir(parents=True, exist_ok=True)
    write_records(args.out / "essays.csv", result.essays, OUTPUT_COLUMNS)
    print("\n".join(summary_lines(result, rated_items(args.ratings) if args.ratings else None)))
    print(f"\nSaved to {args.out}/essays.csv (holds the essay texts: keep it on the server)")
    return 1 if result.unmatched or result.duplicate_keys else 0


if __name__ == "__main__":
    sys.exit(main())
