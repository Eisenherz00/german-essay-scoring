"""Tests for scripts/harmonise.py and scripts/make_synthetic.py on a neutral toy layout."""

import contextlib
import csv
import io
from pathlib import Path

import openpyxl
import pytest

import harmonise
import make_synthetic
from harmonise import RowIssue, band_of, load_config, normalise_header, parse_id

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


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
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
    with (out / "ratings.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {"code": code, "rows": rows, "printed": printed.getvalue(), "config": config_path, "data": data}


def rows_of(toy: dict[str, object], set_id: str) -> list[dict[str, str]]:
    """Returns the harmonised rows of one set."""
    return [r for r in toy["rows"] if r["set_id"] == set_id]  # type: ignore[union-attr]


def test_round_trip_has_no_issues(toy: dict[str, object]) -> None:
    """Harmonises synthetic workbooks of both layouts without issues."""
    assert toy["code"] == 0


@pytest.mark.parametrize("set_id", ["set_a", "set_b"], ids=["by-code", "by-text"])
def test_round_trip_keeps_every_rating(toy: dict[str, object], set_id: str) -> None:
    """Keeps one row per rating, including the repeated session and the partial rater."""
    rows = rows_of(toy, set_id)

    assert len(rows) == EXPECTED_ROWS


@pytest.mark.parametrize("set_id", ["set_a", "set_b"], ids=["by-code", "by-text"])
def test_reference_rows_cover_every_item_once(toy: dict[str, object], set_id: str) -> None:
    """Marks exactly one reference rating per item."""
    reference = [r for r in rows_of(toy, set_id) if r["is_reference"] == "1"]

    assert len(reference) == ITEMS


def test_repeated_session_is_numbered_as_second_attempt(toy: dict[str, object]) -> None:
    """Numbers the second session of the same rater as attempt 2."""
    second = [r for r in rows_of(toy, "set_a") if r["attempt"] == "2"]

    assert len(second) == ITEMS


def test_points_follow_the_scale_of_each_task(toy: dict[str, object]) -> None:
    """Uses the wide scale for task 1 and the narrow scale for task 2."""
    scales = {(r["task"], r["scale"]) for r in toy["rows"]}  # type: ignore[union-attr]

    assert scales == {("1", "wide"), ("2", "narrow")}


def test_reference_colour_becomes_a_flag_only_where_filled(toy: dict[str, object]) -> None:
    """Maps the reference fill to a flag in set_a and leaves it empty in the flags_only set_b."""
    flags = {(r["set_id"], r["flag"]) for r in toy["rows"] if r["is_reference"] == "1"}  # type: ignore[union-attr]

    assert flags == {("set_a", "reference"), ("set_b", "")}


@pytest.mark.parametrize(
    ("value", "expected"),
    [(12.0, "12"), (" 12\xa0\xa0", "12"), ("12.0", "12"), ("A7", "A7"), ("007", "7"), ("00", "0"),
     ("0.00", "0"), ("\ufeff0", "0")],
    ids=["float", "padded-text", "float-text", "code", "leading-zeros", "zero-padded-zero",
         "zero-with-decimals", "zero-width-char"],
)
def test_parse_id_normalises_number_formats(value: object, expected: str) -> None:
    """Returns ids as canonical text whatever their cell format."""
    rater_id = parse_id(value)

    assert rater_id == expected


def test_band_of_rejects_values_off_the_scale() -> None:
    """Raises a RowIssue for a value that is not a level of the scale."""
    with pytest.raises(RowIssue):
        band_of(3.3, (0.0, 2.5, 5.0, 7.5, 10.0), "points_off_scale", "pts")


def test_harmonise_reports_mismatching_points_and_code(toy: dict[str, object], tmp_path: Path) -> None:
    """Records a points_code_mismatch issue, without values, when the two scores disagree."""
    data = tmp_path / "data"
    source = toy["data"] / "set_b/by_text.xlsx"  # type: ignore[operator]
    wb = openpyxl.load_workbook(source)
    wb.active.cell(row=2, column=3).value = 7.5  # points of band 3, while the stored code says otherwise
    wb.active.cell(row=2, column=4).value = 0
    (data / "set_b").mkdir(parents=True)
    wb.save(data / "set_b/by_text.xlsx")
    config = load_config(toy["config"])  # type: ignore[arg-type]
    spec = next(s for s in config.files if s.set_id == "set_b")

    result = harmonise.harmonise_file(data, spec, config)

    assert result.issues == [{"source_file": "set_b/by_text.xlsx", "source_row": 2, "column": "pts",
                              "issue": "points_code_mismatch", "task": 1, "is_reference": 1}]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("points\nin  file", "points in file"), ("\xa0rater\xa0", "rater"), (None, "")],
    ids=["line-break-and-double-space", "non-breaking-spaces", "empty"],
)
def test_normalise_header_collapses_whitespace(value: object, expected: str) -> None:
    """Turns line breaks, non-breaking spaces and repeated spaces into single spaces."""
    name = normalise_header(value)

    assert name == expected


def test_header_with_line_break_still_matches(toy: dict[str, object], tmp_path: Path) -> None:
    """Finds a configured column whose header cell has a line break and other case."""
    source = toy["data"] / "set_b/by_text.xlsx"  # type: ignore[operator]
    wb = openpyxl.load_workbook(source)
    wb.active.cell(row=1, column=3).value = "PTS\n"
    (tmp_path / "set_b").mkdir()
    wb.save(tmp_path / "set_b/by_text.xlsx")
    config = load_config(toy["config"])  # type: ignore[arg-type]
    spec = next(s for s in config.files if s.set_id == "set_b")

    result = harmonise.harmonise_file(tmp_path, spec, config)

    assert result.issues == []


def test_missing_column_skips_the_file_and_keeps_going(toy: dict[str, object], tmp_path: Path) -> None:
    """Reports a file without a configured column as skipped, harmonises the others, returns 1."""
    data = tmp_path / "data"
    for name in ("set_a/by_code.xlsx", "set_b/by_text.xlsx"):
        wb = openpyxl.load_workbook(toy["data"] / name)  # type: ignore[operator]
        if name.startswith("set_b"):
            wb.active.cell(row=1, column=3).value = "renamed"
        (data / name).parent.mkdir(parents=True, exist_ok=True)
        wb.save(data / name)
    printed = io.StringIO()

    with contextlib.redirect_stdout(printed):
        code = harmonise.main(["--config", str(toy["config"]), "--root", str(data), "--out", str(tmp_path / "out")])

    assert (code, "SKIPPED: no column for points ('pts'); header: rater | label | renamed | stored") == (
        1, next(line.split(": ", 1)[1] for line in printed.getvalue().splitlines() if "SKIPPED" in line))


def test_off_scale_reference_scores_are_summarised_by_value(toy: dict[str, object], tmp_path: Path) -> None:
    """Prints the off-scale values and marks the rows as reference rows, without saving the values."""
    source = toy["data"] / "set_b/by_text.xlsx"  # type: ignore[operator]
    wb = openpyxl.load_workbook(source)
    wb.active.cell(row=2, column=3).value = 6.25  # row 2 is the reference rating of task 1
    wb.active.cell(row=2, column=4).value = None
    (tmp_path / "set_b").mkdir()
    wb.save(tmp_path / "set_b/by_text.xlsx")
    config = load_config(toy["config"])  # type: ignore[arg-type]
    spec = next(s for s in config.files if s.set_id == "set_b")

    lines = harmonise.issue_lines(harmonise.harmonise_file(tmp_path, spec, config))

    assert lines == ["    issue points_off_scale: 1 (reference rows 1; by task {'1': 1}); "
                     "values not on the scale: 6.25"]


def test_reference_consistency_counts_disagreeing_and_missing_items() -> None:
    """Counts items whose reference band differs across years, and items a year lacks."""
    def ref(year: int, performance: int, band: int) -> dict[str, object]:
        return {"set_id": "s", "year": year, "task": 1, "performance": performance, "criterion": "alpha",
                "is_reference": 1, "attempt": 1, "band": band}
    rows = [ref(2020, 1, 2), ref(2021, 1, 2), ref(2022, 1, 3),
            ref(2020, 2, 0), ref(2021, 2, 0)]

    lines = harmonise.reference_consistency(rows)

    assert lines == ["- s: years 2020, 2021, 2022; items 2; items where the years disagree 1; "
                     "items off the majority by year {2020: 0, 2021: 0, 2022: 1}; "
                     "items missing by year {2020: 0, 2021: 0, 2022: 1}"]
