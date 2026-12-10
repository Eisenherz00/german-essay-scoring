"""Tests for german_essay_scoring.extract_essays with a fake model on toy essay PDFs."""

import re
from dataclasses import dataclass
from pathlib import Path

import pytest
from make_synthetic import write_text_pdf

from german_essay_scoring import extract_essays
from german_essay_scoring.config import EssayLayout
from german_essay_scoring.extract_essays import EssayText, essay_text, header_numbers
from german_essay_scoring.tables import Row, read_rows

TOY_CONFIG = """
[essays]
subdir = "essays"
file_pattern = 'Task (?P<task>\\d+)_Example (?P<performance>\\d+)\\.pdf$'
heading_pattern = '^(?:Task \\d+|\\d+ words)$'
ignore_pattern = 'sheet'
level_pattern = '^(?P<level>L\\d)_'
"""
AN_ESSAY = "L1_a/Task 1_Example 2.pdf"
FIRST_LINE_IS_HEADER = '{"header_lines": [1]}'


@dataclass(frozen=True, kw_only=True)
class Run:
    """Holds the exit code, table rows and print-out of one run."""

    code: int
    rows: list[Row]
    printed: str


def run(tmp_path: Path, capsys: pytest.CaptureFixture[str], files: list[str], answer: str) -> Run:
    """Extracts PDFs of the same three lines with a model that always gives the same answer."""
    for name in files:
        write_text_pdf(tmp_path / "data" / "essays" / name, ["Task 1", "Grüße, ich gehen Haus", "Anna"])
    (tmp_path / "data" / "essays").mkdir(parents=True, exist_ok=True)
    config = tmp_path / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    argv = ["--config", str(config), "--root", str(tmp_path / "data"), "--model", "any", "--out", str(tmp_path)]
    code = extract_essays.main(argv, lambda name: lambda prompt: answer)
    return Run(code=code, rows=read_rows(tmp_path / "essays.csv"), printed=capsys.readouterr().out)


def test_essay_is_written_unchanged_without_its_header(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keeps learner errors and umlauts, and takes the ids from folder and file name."""
    result = run(tmp_path, capsys, [AN_ESSAY], FIRST_LINE_IS_HEADER)

    assert [(r["level"], r["set_id"], r["task"], r["performance"], r["text"]) for r in result.rows] == [
        ("L1", "L1_a", "1", "2", "Grüße, ich gehen Haus\nAnna")]


def test_summary_never_prints_the_essay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keeps the essay text out of the print-out."""
    result = run(tmp_path, capsys, [AN_ESSAY], '{"header_lines": []}')

    assert "Haus" not in result.printed


@pytest.mark.parametrize(
    ("files", "answer", "expected"),
    [([AN_ESSAY], FIRST_LINE_IS_HEADER, 0), ([AN_ESSAY], "sorry", 0),
     ([AN_ESSAY, "L1_a/sheet.pdf"], FIRST_LINE_IS_HEADER, 0),
     ([AN_ESSAY, "notes.pdf"], FIRST_LINE_IS_HEADER, 1),
     ([AN_ESSAY, "L1_a/copy/Task 1_Example 2.pdf"], FIRST_LINE_IS_HEADER, 1), ([], FIRST_LINE_IS_HEADER, 1)],
    ids=["good", "unusable-answer", "ignored-name", "unmatched-name", "duplicate-key", "no-essay"],
)
def test_exit_code_reports_missing_or_ambiguous_essays(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], files: list[str], answer: str, expected: int) -> None:
    """Returns 0 only when every PDF gave its own essay."""
    result = run(tmp_path, capsys, files, answer)

    assert result.code == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [('{"header_lines": []}', "header lines missed 1, other lines dropped 0"),
     ('{"header_lines": [1, 3]}', "header lines missed 0, other lines dropped 1"), ("sorry", "no usable answer")],
    ids=["header-missed", "essay-line-dropped", "unusable"],
)
def test_wrong_model_answer_is_corrected_by_the_rules(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], answer: str, expected: str) -> None:
    """Writes the right essay whatever the model says, and names the file and the mistake."""
    result = run(tmp_path, capsys, [AN_ESSAY], answer)

    assert (result.rows[0]["text"], f"{AN_ESSAY}: {expected}" in result.printed) == (
        "Grüße, ich gehen Haus\nAnna", True)


def test_summary_counts_how_often_the_model_was_right(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Counts the essays on which model and rules agree."""
    result = run(tmp_path, capsys, [AN_ESSAY, "L1_b/Task 1_Example 2.pdf"], FIRST_LINE_IS_HEADER)

    assert "model and rules agree on the header lines: 2/2" in result.printed


LAYOUT = EssayLayout(subdir="", file_pattern=re.compile("x"), heading_pattern=re.compile(r"^(?:Task \d+|\d+ words)$"),
                     ignore_pattern=None, level_pattern=re.compile("x"), synthetic={})


@pytest.mark.parametrize(
    ("page", "answer", "expected"),
    [("Task 1\n\nfirst\n\nsecond\n\n90 words", '{"header_lines": [1, 4]}',
      EssayText(text="first\n\nsecond", header_lines=2, difference=None)),
     ("Task 1\n", FIRST_LINE_IS_HEADER, EssayText(text="", header_lines=1, difference="no usable answer")),
     ("", FIRST_LINE_IS_HEADER, EssayText(text="", header_lines=0, difference="no usable answer"))],
    ids=["paragraphs-kept", "only-header", "no-text-layer"],
)
def test_essay_text_drops_headers_and_blank_edges(page: str, answer: str, expected: EssayText) -> None:
    """Keeps paragraph breaks, drops labels at both ends, and leaves nothing of a page without an essay."""
    found = essay_text([page], LAYOUT, lambda prompt: answer)

    assert found == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [('```json\n{"header_lines": [1, 2]}\n```', {1, 2}), ('{"header_lines": []}', set()), ("", None),
     ("prose", None), ('{"lines": [1]}', None), ('{"header_lines": ["1"]}', None),
     ('{"header_lines": [4]}', None), ('{"header_lines": [1, 2, 3]}', None), ('{"header_lines": [1', None)],
    ids=["fenced", "no-header", "empty", "prose", "wrong-key", "text-number", "no-such-line", "all-lines", "cut-off"],
)
def test_header_numbers_accepts_only_possible_lines(answer: str, expected: set[int] | None) -> None:
    """Reads line numbers from a three-line text and rejects impossible answers."""
    numbers = header_numbers(answer, 3)

    assert numbers == expected
