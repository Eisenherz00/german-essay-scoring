"""Tests for german_essay_scoring.harmonise on synthetic workbooks of a neutral toy layout."""

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import make_synthetic
import openpyxl
import pytest

from german_essay_scoring import harmonise
from german_essay_scoring.config import FileSpec, RatingLayout, canonical_id, load_config, require
from german_essay_scoring.harmonise import Issue, Rating, RowIssue, band_of, normalise_header
from german_essay_scoring.tables import Row, read_rows

RATERS = 6
TOY_CONFIG = """
reference_id = "0"
zero_tokens = ["Z"]
missing_tokens = ["#N/A"]
text_pattern = '^L\\d_T(?P<task>\\d)P(?P<performance>\\d)[:_]\\s*(?P<criterion>\\w+)$'
text_template = "{level}_T{task}P{performance}: {criterion}"

[flags]
"FFFF0000" = "too_strict"
"FF00FF00" = "too_lenient"
"FFFFFF00" = "reference"

[scales.wide]
file_codes = [0, 5, 10, 15, 20]
points = [0, 2.5, 5, 7.5, 10]

[scales.narrow]
file_codes = [0, 2, 4, 6, 8]
points = [0, 1, 2, 3, 4]

[[code_blocks]]
level = "L1"
first_code = 100
tasks = [1, 2]
performances = [1, 2]
criteria = ["alpha", "beta"]

[[scale_rules]]
level = "L1"
tasks = [1]
criteria = ["alpha", "beta"]
scale = "wide"

[[scale_rules]]
level = "L1"
tasks = [2]
criteria = ["alpha", "beta"]
scale = "narrow"

[[files]]
path = "set_a/by_code.xlsx"
sheet = "data"
level = "L1"
year = 2020
set_id = "set_a"
criterion_source = "code"
quirks = ["id_as_padded_text"]
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"
centre = "site"

[[files]]
path = "set_b/by_text.xlsx"
level = "L1"
year = 2021
set_id = "set_b"
criterion_source = "text"
quirks = ["zero_as_token"]
fills = "flags_only"
[files.columns]
rater_id = "rater"
criterion_text = "label"
points = "pts"
file_code = "stored"
"""
ITEMS = 2 * 2 * 2  # tasks x performances x criteria
# reference + RATERS + one repeated session, minus the last task (4 items) for one rater
EXPECTED_ROWS = (1 + RATERS + 1) * ITEMS - 4


@dataclass(frozen=True, kw_only=True)
class Toy:
    """Holds the exit code, rows and print-out of one run, and the config and data it used."""

    code: int
    rows: list[Row]
    printed: str
    config: Path
    data: Path

    def layout(self) -> RatingLayout:
        """Returns the toy rating layout."""
        return require(load_config(self.config).ratings, "ratings")

    def spec(self, set_id: str) -> FileSpec:
        """Returns the toy file spec of one set."""
        return next(s for s in self.layout().files if s.set_id == set_id)


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Toy:
    """Writes the toy config and synthetic workbooks, harmonises them and returns the results."""
    base = tmp_path_factory.mktemp("toy")
    config_path = base / "config.toml"
    config_path.write_text(TOY_CONFIG, encoding="utf-8")
    data, out = base / "data", base / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        make_synthetic.main(["--config", str(config_path), "--out", str(data),
                             "--raters", str(RATERS), "--seed", "7"])
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = harmonise.main(["--config", str(config_path), "--root", str(data), "--out", str(out)])
    return Toy(code=code, rows=read_rows(out / "ratings.csv"), printed=printed.getvalue(), config=config_path,
               data=data)


def rows_of(toy: Toy, set_id: str) -> list[Row]:
    """Returns the harmonised rows of one set."""
    return [r for r in toy.rows if r["set_id"] == set_id]


def test_round_trip_has_no_issues(toy: Toy) -> None:
    """Harmonises synthetic workbooks of both layouts without issues."""
    assert toy.code == 0


@pytest.mark.parametrize("set_id", ["set_a", "set_b"], ids=["by-code", "by-text"])
def test_round_trip_keeps_every_rating(toy: Toy, set_id: str) -> None:
    """Keeps one row per rating, including the repeated session and the partial rater."""
    rows = rows_of(toy, set_id)

    assert len(rows) == EXPECTED_ROWS


@pytest.mark.parametrize("set_id", ["set_a", "set_b"], ids=["by-code", "by-text"])
def test_reference_rows_cover_every_item_once(toy: Toy, set_id: str) -> None:
    """Marks exactly one reference rating per item."""
    reference = [r for r in rows_of(toy, set_id) if r["is_reference"] == "1"]

    assert len(reference) == ITEMS


def test_repeated_session_is_numbered_as_second_attempt(toy: Toy) -> None:
    """Numbers the second session of the same rater as attempt 2."""
    second = [r for r in rows_of(toy, "set_a") if r["attempt"] == "2"]

    assert len(second) == ITEMS


def test_points_follow_the_scale_of_each_task(toy: Toy) -> None:
    """Uses the wide scale for task 1 and the narrow scale for task 2."""
    scales = {(r["task"], r["scale"]) for r in toy.rows}

    assert scales == {("1", "wide"), ("2", "narrow")}


def test_reference_colour_becomes_a_flag_only_where_filled(toy: Toy) -> None:
    """Maps the reference fill to a flag in set_a and leaves it empty in the flags_only set_b."""
    flags = {(r["set_id"], r["flag"]) for r in toy.rows if r["is_reference"] == "1"}

    assert flags == {("set_a", "reference"), ("set_b", "")}


@pytest.mark.parametrize(
    ("value", "expected"),
    [(12.0, "12"), (" 12\xa0\xa0", "12"), ("12.0", "12"), ("A7", "A7"), ("007", "7"), ("00", "0"),
     ("0.00", "0"), ("\ufeff0", "0")],
    ids=["float", "padded-text", "float-text", "code", "leading-zeros", "zero-padded-zero",
         "zero-with-decimals", "zero-width-char"],
)
def test_canonical_id_normalises_number_formats(value: object, expected: str) -> None:
    """Returns ids as canonical text whatever their cell format."""
    rater_id = canonical_id(value)

    assert rater_id == expected


def test_band_of_rejects_values_off_the_scale() -> None:
    """Raises a RowIssue for a value that is not a level of the scale."""
    with pytest.raises(RowIssue):
        band_of(3.3, (0.0, 2.5, 5.0, 7.5, 10.0), "points_off_scale", "pts")


def test_harmonise_reports_mismatching_points_and_code(toy: Toy, tmp_path: Path) -> None:
    """Records a points_code_mismatch issue, without values, when the two scores disagree."""
    data = tmp_path / "data"
    source = toy.data / "set_b/by_text.xlsx"
    wb = openpyxl.load_workbook(source)
    wb.worksheets[0].cell(row=2, column=3).value = 7.5  # points of band 3, while the stored code says otherwise
    wb.worksheets[0].cell(row=2, column=4).value = 0
    (data / "set_b").mkdir(parents=True)
    wb.save(data / "set_b/by_text.xlsx")
    layout, spec = toy.layout(), toy.spec("set_b")

    result = harmonise.harmonise_file(data, spec, layout)

    assert result.issues == [Issue(source_file="set_b/by_text.xlsx", source_row=2, column="pts",
                                   issue="points_code_mismatch", task=1, is_reference=1)]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("points\nin  file", "points in file"), ("\xa0rater\xa0", "rater"), (None, "")],
    ids=["line-break-and-double-space", "non-breaking-spaces", "empty"],
)
def test_normalise_header_collapses_whitespace(value: object, expected: str) -> None:
    """Turns line breaks, non-breaking spaces and repeated spaces into single spaces."""
    name = normalise_header(value)

    assert name == expected


def test_header_with_line_break_still_matches(toy: Toy, tmp_path: Path) -> None:
    """Finds a configured column whose header cell has a line break and other case."""
    source = toy.data / "set_b/by_text.xlsx"
    wb = openpyxl.load_workbook(source)
    wb.worksheets[0].cell(row=1, column=3).value = "PTS\n"
    (tmp_path / "set_b").mkdir()
    wb.save(tmp_path / "set_b/by_text.xlsx")
    layout, spec = toy.layout(), toy.spec("set_b")

    result = harmonise.harmonise_file(tmp_path, spec, layout)

    assert result.issues == []


@dataclass(frozen=True, kw_only=True)
class Run:
    """Holds the exit code and print-out of one harmonise run."""

    code: int
    printed: str


@pytest.fixture
def renamed_column_run(toy: Toy, tmp_path: Path) -> Run:
    """Harmonises copies of the toy workbooks in which set_b's points column is renamed."""
    data = tmp_path / "data"
    for name in ("set_a/by_code.xlsx", "set_b/by_text.xlsx"):
        wb = openpyxl.load_workbook(toy.data / name)
        if name.startswith("set_b"):
            wb.worksheets[0].cell(row=1, column=3).value = "renamed"
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        wb.save(data / name)
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = harmonise.main(["--config", str(toy.config), "--root", str(data), "--out", str(tmp_path / "out")])
    return Run(code=code, printed=printed.getvalue())


def test_missing_column_skips_the_file_with_the_header_shown(renamed_column_run: Run) -> None:
    """Reports the file without a configured column as skipped and shows its header."""
    lines = renamed_column_run.printed.splitlines()

    assert "- L1 2021 (set_b): SKIPPED: no column for points ('pts'); header: rater | label | renamed | stored" in lines


def test_missing_column_still_harmonises_the_other_files(renamed_column_run: Run) -> None:
    """Harmonises set_a although set_b is skipped."""
    lines = renamed_column_run.printed.splitlines()

    assert any(line.startswith("- L1 2020 (set_a): read ") for line in lines)


def test_missing_column_makes_the_run_return_one(renamed_column_run: Run) -> None:
    """Returns 1 because a file was skipped."""
    code = renamed_column_run.code

    assert code == 1


@pytest.mark.parametrize("code", [100.5, "100.5"], ids=["number", "text"])
def test_fractional_criterion_code_is_an_issue(toy: Toy, code: object) -> None:
    """Reports a criterion code that is not a whole number instead of rounding it to a known code."""
    layout, spec = toy.layout(), toy.spec("set_a")
    cells: dict[str, object] = {"rater_id": 1, "criterion_code": code, "file_code": 0}

    with pytest.raises(RowIssue, match="unknown_criterion_code"):
        harmonise.harmonise_row(cells, "none", spec, layout, 2)


def test_off_scale_reference_scores_are_summarised_by_value(toy: Toy, tmp_path: Path) -> None:
    """Prints the off-scale values and marks the rows as reference rows, without saving the values."""
    source = toy.data / "set_b/by_text.xlsx"
    wb = openpyxl.load_workbook(source)
    wb.worksheets[0].cell(row=2, column=3).value = 6.25  # row 2 is the reference rating of task 1
    wb.worksheets[0].cell(row=2, column=4).value = None
    (tmp_path / "set_b").mkdir()
    wb.save(tmp_path / "set_b/by_text.xlsx")
    layout, spec = toy.layout(), toy.spec("set_b")

    lines = harmonise.issue_lines(harmonise.harmonise_file(tmp_path, spec, layout))

    assert lines == [("    issue points_off_scale: 1 (reference rows 1; by task {'1': 1}); "
                      "values not on the scale: 6.25")]


def test_reference_consistency_counts_items_by_year() -> None:
    """Counts items whose reference band differs across years, and items a year lacks."""
    def ref(year: int, performance: int, band: int) -> Rating:
        return Rating(level="L1", year=year, set_id="s", task=1, performance=performance, criterion="alpha",
                      rater_id="0", attempt=1, is_reference=1, band=band, points=band, scale="wide", flag="",
                      country="", centre="", source_file="f", source_row=2)
    rows = [ref(2020, 1, 2), ref(2021, 1, 2), ref(2022, 1, 3),
            ref(2020, 2, 0), ref(2021, 2, 0)]

    lines = harmonise.reference_consistency(rows)

    assert lines == [("- s: years 2020, 2021, 2022; items 2; items where the years disagree 1; "
                      "items off the majority by year {2020: 0, 2021: 0, 2022: 1}; "
                      "items missing by year {2020: 0, 2021: 0, 2022: 1}")]
