"""Tests for scripts/extract_tasks.py on synthetic task sheets of a neutral toy layout."""

import contextlib
import csv
import io
import re
from pathlib import Path

import pytest

import extract_tasks
import harmonise
import make_synthetic
from extract_tasks import TaskLayout, split_sheet
from pdf_helpers import write_pdf
from show_pdf import layout_page_texts

TOY_CONFIG = """
reference_id = "0"
text_pattern = '^(?P<task>\\d)(?P<performance>\\d)(?P<criterion>\\w+)$'

[scales.wide]
file_codes = [0, 5, 10, 15, 20]
points = [0, 2.5, 5, 7.5, 10]

[[code_blocks]]
level = "L1"
first_code = 100
tasks = [1, 2]
performances = [1, 2]
criteria = ["alpha"]

[[scale_rules]]
level = "L1"
tasks = [1, 2]
criteria = ["alpha"]
scale = "wide"

[[files]]
path = "ratings/set_a.xlsx"
level = "L1"
year = 2020
set_id = "L1_set_a"
criterion_source = "code"
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"

[tasks]
subdir = "sheets"
task_start = '^\\s*Task\\s*(?P<task>\\d+)\\s+Time:\\s*(?P<minutes>\\d+)'
header_pattern = '^\\s*(?:Page \\d+|\\d+|EXAM L\\d MATERIAL)\\s*$'
level_pattern = '^(?P<level>L\\d)_'

[[tasks.files]]
set_id = "L1_set_a"
path = "task sheet.pdf"

[[tasks.files]]
set_id = "L1_set_b"
path = "absent.pdf"

[tasks.synthetic.L1]
header = "Page 9\\n4711\\nEXAM L1 MATERIAL"
task_line = "Task {task} Time: {minutes} min"
minutes = [20, 25]
"""


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Writes synthetic workbooks and task sheets, harmonises them and extracts the tasks."""
    base = tmp_path_factory.mktemp("toy")
    config = base / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    data, out = base / "data", base / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        make_synthetic.main(["--config", str(config), "--out", str(data), "--raters", "3"])
        harmonise.main(["--config", str(config), "--root", str(data), "--out", str(out)])
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        extract_tasks.main(["--config", str(config), "--root", str(data),
                            "--ratings", str(out / "ratings.csv"), "--out", str(out)])
    with (out / "tasks.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {"rows": rows, "printed": printed.getvalue()}


def test_each_task_gets_its_minutes_and_text(toy: dict[str, object]) -> None:
    """Writes one row per task with the minutes from its start line and the words below it."""
    rows = [(r["level"], r["set_id"], r["task"], r["minutes"], r["words"])
            for r in toy["rows"]]  # type: ignore[union-attr]

    assert rows == [("L1", "L1_set_a", "1", "20", str(make_synthetic.TASK_WORDS)),
                    ("L1", "L1_set_a", "2", "25", str(make_synthetic.TASK_WORDS))]


def test_summary_counts_header_lines_and_reports_missing_files(toy: dict[str, object]) -> None:
    """Counts the three dropped header lines and reports the configured file that is absent."""
    printed = str(toy["printed"])

    assert ("- L1_set_a: tasks [1, 2]; words by task {1: 40, 2: 40}; minutes by task {1: 20, 2: 25}; "
            "header lines dropped 3; lines before the first task 0; repeated task starts 0; "
            "rated tasks without text []" in printed
            and "- L1_set_b: file not found" in printed)


LAYOUT = TaskLayout(subdir="", task_start=re.compile(r"^Task (?P<task>\d+)(?: Time: (?P<minutes>\d+))?"),
                    header_pattern=re.compile(r"^Page \d+$"), level_pattern=re.compile("x"), files=())


@pytest.mark.parametrize(
    ("pages", "expected"),
    [(["stray\nTask 1 Time: 5\na\n\nb\n", "Page 2\nTask 2\nc"],
      ({1: (5, "a\n\nb"), 2: (None, "c")}, 1, 1, 0)),
     (["Task 1 Time: 5\na\nTask 1\nb"], ({1: (5, "a\nb")}, 0, 0, 1))],
    ids=["stray-line-header-and-missing-minutes", "repeated-start-keeps-minutes"],
)
def test_split_sheet_cuts_at_start_lines(pages: list[str], expected: tuple[object, ...]) -> None:
    """Splits at start lines, drops headers and counts stray lines and repeated starts."""
    sheet = split_sheet(pages, LAYOUT)

    assert (sheet.tasks, sheet.header_lines, sheet.lines_before_first_task, sheet.repeated_starts) == expected


def test_missing_file_is_reported_not_raised() -> None:
    """Returns a 'file not found' line for an absent sheet."""
    line = extract_tasks.sheet_line("s", None, {1})

    assert line == "- s: file not found"


def test_text_stored_out_of_order_goes_to_the_task_it_stands_under(tmp_path: Path) -> None:
    """Assigns text by its place on the page when the PDF stores both start lines first."""
    pdf = tmp_path / "sheet.pdf"
    write_pdf(pdf, b"".join(
        b"BT /F1 10 Tf 1 0 0 1 %d %d Tm (%s) Tj ET " % cell
        for cell in [(50, 160, b"Task 1"), (50, 80, b"Task 2"), (50, 60, b"second"),
                     (50, 140, b"first"), (150, 140, b"aside")]))

    sheet = split_sheet(layout_page_texts(pdf), LAYOUT)

    assert sheet.tasks == {1: (None, "first aside"), 2: (None, "second")}


def test_text_from_the_config_replaces_the_sheet_file(tmp_path: Path) -> None:
    """Takes the tasks from the config's text when a sheet has one."""
    config = tmp_path / "config.toml"
    config.write_text("""
[tasks]
subdir = "docs"
task_start = '^Task (?P<task>\\d+)'
header_pattern = '^Page'
level_pattern = '^(?P<level>L1)_'
[[tasks.files]]
set_id = "L1_a"
path = "image.pdf"
text = '''
Task 1
first
Task 2
second
'''
""", encoding="utf-8")

    with contextlib.redirect_stdout(io.StringIO()):
        extract_tasks.main(["--config", str(config), "--root", str(tmp_path), "--out", str(tmp_path)])

    with (tmp_path / "tasks.csv").open(encoding="utf-8") as fh:
        rows = [(r["task"], r["text"]) for r in csv.DictReader(fh)]
    assert rows == [("1", "first"), ("2", "second")]
