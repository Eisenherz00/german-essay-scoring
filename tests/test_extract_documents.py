"""Tests for scripts/extract_documents.py on synthetic documents of a neutral toy layout."""

import contextlib
import csv
import io

from pathlib import Path

import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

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
        f"- criteria L1_a: pages 1 (empty 0); words {make_synthetic.DOCUMENT_WORDS}; characters dropped 0; text group A",
        f"- criteria L1_b: pages 1 (empty 0); words {make_synthetic.DOCUMENT_WORDS}; characters dropped 0; text group A",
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


def write_pdf(path: Path, content: bytes) -> None:
    """Writes a one-page PDF with the given content stream and a Courier font named F1."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=200)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Courier"),
    })
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    stream = DecodedStreamObject()
    stream.set_data(content)
    page[NameObject("/Contents")] = writer._add_object(stream)
    with path.open("wb") as fh:
        writer.write(fh)


# Cells written column by column, as a table's PDF stores them.
TABLE = (b"BT /F1 10 Tf 1 0 0 1 50 150 Tm (A) Tj ET BT /F1 10 Tf 1 0 0 1 50 130 Tm (good) Tj ET "
         b"BT /F1 10 Tf 1 0 0 1 200 150 Tm (B) Tj ET BT /F1 10 Tf 1 0 0 1 200 130 Tm (fair) Tj ET ")
SIDEWAYS_LABEL = b"BT /F1 10 Tf 0 1 -1 0 20 50 Tm (TASK) Tj ET "


@pytest.mark.parametrize(
    ("content", "expected_dropped"),
    [(TABLE, "0"), (TABLE + SIDEWAYS_LABEL, "4")],
    ids=["no-sideways-text", "sideways-label"],
)
def test_table_rows_stay_together_and_sideways_text_is_counted(
    tmp_path: Path, content: bytes, expected_dropped: str
) -> None:
    """Reads a table row by row with aligned columns and counts the sideways characters it lacks."""
    config = tmp_path / "config.toml"
    config.write_text('[documents]\nsubdir = "docs"\n[[documents.files]]\nkind = "criteria"\n'
                      'set_id = "L1_a"\npath = "c.pdf"\n', encoding="utf-8")
    (tmp_path / "docs" / "L1_a").mkdir(parents=True)
    write_pdf(tmp_path / "docs" / "L1_a" / "c.pdf", content)

    with contextlib.redirect_stdout(io.StringIO()):
        extract_documents.main(["--config", str(config), "--root", str(tmp_path), "--out", str(tmp_path)])

    with (tmp_path / "documents.csv").open(encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    lines = [line for line in row["text"].splitlines() if line]
    assert [line.split() for line in lines] == [["A", "B"], ["good", "fair"]]
    assert lines[0].index("B") == lines[1].index("fair")
    assert row["dropped_chars"] == expected_dropped
