"""Tests for german_essay_scoring.extract_essays on synthetic essay PDFs of a neutral toy layout."""

import contextlib
import io
import re
from dataclasses import dataclass

import pytest

from german_essay_scoring import extract_essays, harmonise, make_synthetic
from german_essay_scoring.config import EssayLayout, load_config, require
from german_essay_scoring.extract_essays import Extraction, essay_text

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
performances = [1, 2, 3]
criteria = ["alpha", "beta"]

[[scale_rules]]
level = "L1"
tasks = [1, 2]
criteria = ["alpha", "beta"]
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

[essays]
subdir = "essays"
file_pattern = 'Task\\s*(?P<task>\\d+)_Example\\s*(?P<performance>\\d+)\\.pdf$'
heading_pattern = '^\\s*(?:EXAM L\\d|Task \\d+|Example \\d+)\\s*$'
level_pattern = '^(?P<level>L\\d)_'

[essays.synthetic.L1]
file = "Task {task}_Example {performance}.pdf"
heading = "EXAM L1\\nTask {task}\\n\\nExample {performance}"
"""
ESSAYS = 2 * 3  # tasks x performances


@dataclass(frozen=True, kw_only=True)
class Toy:
    """Holds the extraction, exit code and print-out of one run on synthetic data."""

    result: Extraction
    code: int
    printed: str


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Toy:
    """Writes synthetic workbooks and essay PDFs plus one stray PDF, harmonises them and extracts them."""
    base = tmp_path_factory.mktemp("toy")
    config = base / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    data, out = base / "data", base / "out"
    (data / "essays" / "notes.pdf").parent.mkdir(parents=True)
    make_synthetic.write_text_pdf(data / "essays" / "notes.pdf", ["not an essay"])
    with contextlib.redirect_stdout(io.StringIO()):
        make_synthetic.main(["--config", str(config), "--out", str(data), "--raters", "3"])
        harmonise.main(["--config", str(config), "--root", str(data), "--out", str(out)])
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = extract_essays.main(["--config", str(config), "--root", str(data),
                                    "--ratings", str(out / "ratings.csv"), "--out", str(out)])
    result = extract_essays.extract(data, require(load_config(config).essays, "essays"))
    return Toy(result=result, code=code, printed=printed.getvalue())


def test_every_synthetic_essay_is_extracted(toy: Toy) -> None:
    """Finds one essay per task and performance, with its keys taken from folder and file name."""
    keys = sorted((e.level, e.set_id, e.task, e.performance) for e in toy.result.essays)

    assert keys == [("L1", "L1_set_a", t, p) for t in (1, 2) for p in (1, 2, 3)]


def test_extracted_text_drops_the_heading(toy: Toy) -> None:
    """Removes the three header lines and keeps the roughly 100 words of text."""
    counts = [(e.header_lines, e.words, "Example" in e.text) for e in toy.result.essays]

    assert counts == [(3, make_synthetic.ESSAY_WORDS, False)] * ESSAYS


def test_extracted_text_keeps_umlauts(toy: Toy) -> None:
    """Reads umlauts and sharp s from the PDFs unchanged."""
    letters = set("".join(e.text for e in toy.result.essays))

    assert letters >= set("äöüßÄÖ")


def test_summary_links_essays_to_ratings(toy: Toy) -> None:
    """Reports that every essay has ratings and every rated item an essay."""
    printed = toy.printed

    assert "- link to ratings: essays with ratings 6/6; rated items without an essay 0" in printed


def test_summary_lists_unmatched_files(toy: Toy) -> None:
    """Names the PDF that does not match the pattern."""
    printed = toy.printed

    assert "    notes.pdf" in printed


def test_unmatched_file_makes_the_run_return_one(toy: Toy) -> None:
    """Returns 1 because one PDF does not match the pattern."""
    code = toy.code

    assert code == 1


@pytest.mark.parametrize(
    ("pages", "expected"),
    [(["Task 1 Example 2\nfirst line\nsecond line"], ("first line\nsecond line", 1)),
     (["\n  first line  \n\n", "second page\n"], ("  first line\n\nsecond page", 0))],
    ids=["heading-dropped", "no-heading-blank-edges-trimmed"],
)
def test_essay_text_cleans_lines(pages: list[str], expected: tuple[str, int]) -> None:
    """Drops heading lines and blank edges, strips line ends and joins pages."""
    layout = EssayLayout(subdir="", file_pattern=re.compile("x"),
                         heading_pattern=re.compile(r"^Task \d+ Example \d+$"),
                         level_pattern=re.compile("x"), synthetic={})

    text = essay_text(pages, layout)

    assert text == expected
