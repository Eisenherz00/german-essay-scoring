"""Extracts task prompts from task-sheet PDFs, one sheet per set, into one table (run on the server).

The layout comes from the [tasks] table of the private TOML config; see
`german_essay_scoring.config.load_tasks` for its keys.

A task's text runs from its start line to the next start line or the end of the sheet;
the start line itself is kept out of the text. Lines are read in the order they stand on
the page, which can differ from the order the PDF stores them in. Each output row is one
task, with the fields of `Task`.

tasks.csv, written to --out, holds the task prompts: it stays on the server.
The printed summary holds counts only, so it is safe to share.

Usage:
    python -m german_essay_scoring.extract_tasks --config private/config.toml --root <data_dir> \\
        --ratings outputs/harmonised/ratings.csv --out outputs/tasks
"""

import argparse
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from german_essay_scoring.config import TaskLayout, TaskSheet, load_config, require
from german_essay_scoring.pdf import layout_page_texts
from german_essay_scoring.tables import columns_of, rated_items, write_records


@dataclass(frozen=True, kw_only=True)
class Task:
    """Holds one extracted task prompt; its fields are the columns of tasks.csv."""

    level: str
    set_id: str
    task: int
    minutes: int | None
    words: int
    source_file: str
    text: str


OUTPUT_COLUMNS = columns_of(Task)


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


def sheet_pages(root: Path, sheet: TaskSheet, layout: TaskLayout) -> list[str] | None:
    """Returns a sheet's page texts: the config's text if it gives one, else the file's; None if absent."""
    if sheet.text is not None:
        return [sheet.text]
    path = root / layout.subdir / sheet.set_id / sheet.path
    return layout_page_texts(path) if path.is_file() else None


def rated_tasks(path: Path) -> dict[str, set[int]]:
    """Returns the tasks that have ratings, per set, from a harmonised ratings table."""
    tasks: dict[str, set[int]] = defaultdict(set)
    for set_id, task, _ in rated_items(path):
        tasks[set_id].add(task)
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
    """Extracts the tasks of every configured sheet, writes tasks.csv, prints counts.

    Returns:
        1 if a configured sheet was not found, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config with a [tasks] table")
    ap.add_argument("--root", type=Path, required=True, help="data folder that holds the tasks subdir")
    ap.add_argument("--ratings", type=Path, help="harmonised ratings.csv, to check every rated task has text")
    ap.add_argument("--out", type=Path, default=Path("outputs/tasks"))
    args = ap.parse_args(argv)
    layout = require(load_config(args.config).tasks, "[tasks] table")
    rated = rated_tasks(args.ratings) if args.ratings else None
    rows: list[Task] = []
    lines: list[str] = []
    missing = 0
    for entry in layout.sheets:
        pages = sheet_pages(args.root, entry, layout)
        sheet = split_sheet(pages, layout) if pages is not None else None
        missing += sheet is None
        lines.append(sheet_line(entry.set_id, sheet, rated.get(entry.set_id, set()) if rated is not None else None))
        for task, (minutes, text) in (sheet.tasks.items() if sheet else []):
            rows.append(Task(level=entry.level, set_id=entry.set_id, task=task, minutes=minutes,
                             words=len(text.split()), source_file=f"{entry.set_id}/{entry.path}", text=text))
    args.out.mkdir(parents=True, exist_ok=True)
    write_records(args.out / "tasks.csv", rows, OUTPUT_COLUMNS)
    print(f"# Extracted {len(rows)} tasks from {len(layout.sheets)} task sheets")
    print("\n".join(lines))
    print(f"\nSaved to {args.out}/tasks.csv (holds the task prompts: keep it on the server)")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
