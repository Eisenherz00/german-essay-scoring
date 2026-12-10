"""Tests for german_essay_scoring.extract_essays with a fake model on toy essay PDFs."""

from dataclasses import dataclass
from pathlib import Path

import pytest
from make_synthetic import write_text_pdf

from german_essay_scoring import extract_essays
from german_essay_scoring.extract_essays import essay_text, header_numbers
from german_essay_scoring.tables import Row, read_rows

TOY_CONFIG = """
[essays]
subdir = "essays"
file_pattern = 'Task (?P<task>\\d+)_Example (?P<performance>\\d+)\\.pdf$'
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
    [([AN_ESSAY], FIRST_LINE_IS_HEADER, 0), ([AN_ESSAY], "sorry", 1),
     ([AN_ESSAY, "notes.pdf"], FIRST_LINE_IS_HEADER, 1),
     ([AN_ESSAY, "L1_a/copy/Task 1_Example 2.pdf"], FIRST_LINE_IS_HEADER, 1), ([], FIRST_LINE_IS_HEADER, 1)],
    ids=["good", "unusable-answer", "unmatched-name", "duplicate-key", "no-essay"],
)
def test_exit_code_reports_missing_or_ambiguous_essays(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], files: list[str], answer: str, expected: int) -> None:
    """Returns 0 only when every PDF gave its own essay."""
    result = run(tmp_path, capsys, files, answer)

    assert result.code == expected


def test_line_dropped_below_the_top_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Names the file in which the model dropped a line from inside the essay."""
    result = run(tmp_path, capsys, [AN_ESSAY], '{"header_lines": [1, 3]}')

    assert f"please check: 1\n    {AN_ESSAY}" in result.printed


def test_essay_text_keeps_paragraph_breaks() -> None:
    """Numbers only lines with text, keeps blank lines inside the essay and trims them at its edges."""
    found = essay_text(["Task 1\n\nfirst\n\nsecond\n\n"], lambda prompt: FIRST_LINE_IS_HEADER)

    assert found == ("first\n\nsecond", {1})


def test_pdf_without_text_is_unusable() -> None:
    """Returns None for a PDF without a text layer, without asking the model for lines that do not exist."""
    found = essay_text([""], lambda prompt: FIRST_LINE_IS_HEADER)

    assert found is None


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
