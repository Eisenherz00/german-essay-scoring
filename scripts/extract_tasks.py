"""Extracts task prompts from task-sheet PDFs, one sheet per set, into one table (run on the server).

The layout comes from the [tasks] table of the private TOML config:

    [tasks]
    subdir = "<folder under --root holding one folder per set>"
    task_start = '<regex for the line that starts a task, with group task, optional group minutes>'
    header_pattern = '<regex for header and footer lines to drop>'
    level_pattern = '<regex on the set id with group level>'

    [[tasks.files]]
    set_id = "<set folder name>"
    path = "<file name inside the set folder>"
    text = "<optional: the sheet's text, used instead of the file when that is only an image>"

A task's text runs from its start line to the next start line or the end of the sheet;
the start line itself is kept out of the text. Lines are read in the order they stand on
the page, which can differ from the order the PDF stores them in. Each output row is one task: level,
set_id, task, minutes, words, source_file, text.

tasks.csv, written to --out, holds the task prompts: it stays on the server.
The printed summary holds counts only, so it is safe to share.

Usage:
    python scripts/extract_tasks.py --config private/config.toml --root <data_dir> \\
        --ratings outputs/harmonised/ratings.csv --out outputs/tasks
"""

import argparse
import csv
import re
import sys
import tomllib
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from show_pdf import layout_page_texts

OUTPUT_COLUMNS = ["level", "set_id", "task", "minutes", "words", "source_file", "text"]


@dataclass(frozen=True, kw_only=True)
class TaskLayout:
    """Holds the task-sheet layout read from the [tasks] table."""

    subdir: str
    task_start: re.Pattern[str]
    header_pattern: re.Pattern[str]
    level_pattern: re.Pattern[str]
    files: tuple[tuple[str, str], ...]  # (set_id, file name)
    texts: dict[str, str] = field(default_factory=dict)  # set_id -> text used instead of the file


def load_layout(path: Path) -> TaskLayout:
    """Reads the [tasks] table of the private config.

    Args:
        path: The TOML config.

    Returns:
        The task-sheet layout.

    Raises:
        KeyError: If the config has no [tasks] table.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))["tasks"]
    return TaskLayout(subdir=raw["subdir"], task_start=re.compile(raw["task_start"]),
                      header_pattern=re.compile(raw["header_pattern"]),
                      level_pattern=re.compile(raw["level_pattern"]),
                      files=tuple((f["set_id"], f["path"]) for f in raw["files"]),
                      texts={f["set_id"]: f["text"] for f in raw["files"] if "text" in f})


@dataclass(frozen=True, kw_only=True)
class Sheet:
    """Holds the tasks found on one sheet and counts of the lines that were not task text."""

    tasks: dict[int, tuple[int | None, str]]  # task -> (minutes, text)
    header_lines: int
    lines_before_first_task: int
    repeated_starts: int


def trim(lines: list[str]) -> str:
    """Joins lines, dropping blank lines at both ends and keeping one of several in a row."""
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def split_sheet(pages: list[str], layout: TaskLayout) -> Sheet:
    """Splits a sheet's text into tasks at the task start lines.

    Args:
        pages: Page texts.
        layout: The task-sheet layout.

    Returns:
        The tasks with their minutes and text, and counts of dropped and stray lines.
    """
    lines = [" ".join(line.split()) for page in pages for line in page.splitlines()]
    kept = [line for line in lines if not layout.header_pattern.match(line)]
    body: dict[int, list[str]] = defaultdict(list)
    minutes: dict[int, int | None] = {}
    before, repeated, current = 0, 0, None
    for line in kept:
        start = layout.task_start.match(line)
        if start:
            current = int(start["task"])
            repeated += current in minutes
            found = start.groupdict().get("minutes")
            minutes[current] = int(found) if found else minutes.get(current)
        elif current is None:
            before += bool(line.strip())
        else:
            body[current].append(line)
    tasks = {t: (minutes[t], trim(body[t])) for t in sorted(minutes)}
    return Sheet(tasks=tasks, header_lines=len(lines) - len(kept),
                 lines_before_first_task=before, repeated_starts=repeated)


def sheet_pages(set_id: str, path: Path, layout: TaskLayout) -> list[str] | None:
    """Returns a sheet's page texts: the config's text if it gives one, else the file's; None if absent."""
    if set_id in layout.texts:
        return [layout.texts[set_id]]
    return layout_page_texts(path) if path.is_file() else None


def rated_tasks(path: Path) -> dict[str, set[int]]:
    """Returns the tasks that have ratings, per set, from a harmonised table."""
    tasks: dict[str, set[int]] = defaultdict(set)
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tasks[row["set_id"]].add(int(row["task"]))
    return tasks


def sheet_line(set_id: str, sheet: Sheet | None, rated: set[int] | None) -> str:
    """Returns one count-only summary line for a set's sheet."""
    if sheet is None:
        return f"- {set_id}: file not found"
    words = {t: len(text.split()) for t, (_, text) in sheet.tasks.items()}
    minutes = {t: m for t, (m, _) in sheet.tasks.items()}
    line = (f"- {set_id}: tasks {sorted(sheet.tasks)}; words by task {words}; minutes by task {minutes}; "
            f"header lines dropped {sheet.header_lines}; lines before the first task "
            f"{sheet.lines_before_first_task}; repeated task starts {sheet.repeated_starts}")
    if rated is not None:
        line += f"; rated tasks without text {sorted(rated - set(sheet.tasks))}"
    return line


def main(argv: Sequence[str] | None = None) -> int:
    """Extracts the tasks of every configured sheet, writes tasks.csv, prints counts."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with a [tasks] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the tasks subdir")
    ap.add_argument("--ratings", type=Path, help="harmonised ratings.csv, to check every rated task has text")
    ap.add_argument("--out", type=Path, default=Path("outputs/tasks"))
    args = ap.parse_args(argv)
    layout = load_layout(args.config)
    rated = rated_tasks(args.ratings) if args.ratings else None
    rows, lines = [], []
    for set_id, name in layout.files:
        path = args.root / layout.subdir / set_id / name
        pages = sheet_pages(set_id, path, layout)
        sheet = split_sheet(pages, layout) if pages is not None else None
        lines.append(sheet_line(set_id, sheet, rated.get(set_id, set()) if rated is not None else None))
        level = layout.level_pattern.search(set_id)
        for task, (minutes, text) in (sheet.tasks.items() if sheet else []):
            rows.append({"level": level["level"] if level else "", "set_id": set_id, "task": task,
                         "minutes": minutes if minutes is not None else "", "words": len(text.split()),
                         "source_file": f"{set_id}/{name}", "text": text})
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "tasks.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"# Extracted {len(rows)} tasks from {len(layout.files)} task sheets")
    print("\n".join(lines))
    print(f"\nSaved to {args.out}/tasks.csv (holds the task prompts: keep it on the server)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
