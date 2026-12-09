"""Tests for scripts/extract_documents.py on synthetic documents of a neutral toy layout."""

import contextlib
import csv
import io

import pytest

import extract_documents
import make_synthetic

TOY_CONFIG = """
reference_id = "0"
text_pattern = '^(?P<task>\\d)(?P<performance>\\d)(?P<criterion>\\w+)$'

[scales.wide]
file_codes = [0, 5, 10, 15, 20]
points = [0, 2.5, 5, 7.5, 10]

[[code_blocks]]
level = "L1"
first_code = 100
tasks = [1]
performances = [1]
criteria = ["alpha"]

[[code_blocks]]
level = "L2"
first_code = 200
tasks = [1]
performances = [1]
criteria = ["alpha"]

[[scale_rules]]
level = "L1"
tasks = [1]
criteria = ["alpha"]
scale = "wide"

[[scale_rules]]
level = "L2"
tasks = [1]
criteria = ["alpha"]
scale = "wide"

[[files]]
path = "r/a.xlsx"
level = "L1"
year = 2020
set_id = "L1_a"
criterion_source = "code"
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"

[[files]]
path = "r/b.xlsx"
level = "L1"
year = 2021
set_id = "L1_b"
criterion_source = "code"
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"

[[files]]
path = "r/c.xlsx"
level = "L2"
year = 2021
set_id = "L2_c"
criterion_source = "code"
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"

[documents]
subdir = "docs"

[[documents.files]]
kind = "criteria"
set_id = "L1_a"
path = "criteria.pdf"

[[documents.files]]
kind = "criteria"
set_id = "L1_b"
path = "criteria (copy).pdf"

[[documents.files]]
kind = "criteria"
set_id = "L2_c"
path = "criteria.pdf"
"""


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> dict[str, object]:
    """Writes synthetic documents, extracts them and returns the rows and the printed summary."""
    base = tmp_path_factory.mktemp("toy")
    config = base / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    data, out = base / "data", base / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        make_synthetic.main(["--config", str(config), "--out", str(data), "--raters", "1"])
    (data / "docs" / "L2_c" / "criteria.pdf").unlink()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        extract_documents.main(["--config", str(config), "--root", str(data), "--out", str(out)])
    with (out / "documents.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {"rows": rows, "printed": printed.getvalue()}


def test_same_text_shares_a_group_and_missing_files_are_reported(toy: dict[str, object]) -> None:
    """Gives two copies of one text the same group and reports the deleted file as not found."""
    printed = str(toy["printed"]).splitlines()

    assert printed[:4] == [
        "# Extracted 2 of 3 documents",
        f"- criteria L1_a: pages 1 (empty 0); words {make_synthetic.DOCUMENT_WORDS}; text group A",
        f"- criteria L1_b: pages 1 (empty 0); words {make_synthetic.DOCUMENT_WORDS}; text group A",
        "- criteria L2_c: file not found",
    ]


def test_rows_hold_the_text(toy: dict[str, object]) -> None:
    """Writes the extracted text of each document to documents.csv."""
    words = [len(r["text"].split()) for r in toy["rows"]]  # type: ignore[union-attr]

    assert words == [make_synthetic.DOCUMENT_WORDS] * 2


@pytest.mark.parametrize(
    ("texts", "expected"),
    [(["a b", "a  b\n", "c"], ["A", "A", "B"]), (["x", "y"], ["A", "B"])],
    ids=["whitespace-ignored", "different"],
)
def test_group_letters_compare_normalised_text(texts: list[str], expected: list[str]) -> None:
    """Compares texts with whitespace runs collapsed."""
    rows: list[dict[str, object]] = [{"kind": "k", "text": t} for t in texts]

    extract_documents.group_letters(rows)

    assert [r["text_group"] for r in rows] == expected
