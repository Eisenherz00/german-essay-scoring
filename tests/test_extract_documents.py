"""Tests for german_essay_scoring.extract_documents on synthetic documents of a neutral toy layout."""

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import make_synthetic
import pytest
from pdf_helpers import write_pdf

from german_essay_scoring import extract_documents
from german_essay_scoring.extract_documents import Document
from german_essay_scoring.tables import Row, read_rows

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


@dataclass(frozen=True, kw_only=True)
class Toy:
    """Holds the document rows, exit code and print-out of one run on synthetic data."""

    rows: list[Row]
    code: int
    printed: str


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Toy:
    """Writes synthetic documents, deletes one, and extracts the others."""
    base = tmp_path_factory.mktemp("toy")
    config = base / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    data, out = base / "data", base / "out"
    with contextlib.redirect_stdout(io.StringIO()):
        make_synthetic.main(["--config", str(config), "--out", str(data), "--raters", "2"])
    (data / "docs" / "L2_c" / "criteria.pdf").unlink()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        code = extract_documents.main(["--config", str(config), "--root", str(data), "--out", str(out)])
    return Toy(rows=read_rows(out / "documents.csv"), code=code, printed=printed.getvalue())


def test_same_text_shares_a_group(toy: Toy) -> None:
    """Gives two copies of one text the same group."""
    printed = toy.printed.splitlines()

    words = make_synthetic.DOCUMENT_WORDS

    assert printed[:3] == [
        "# Extracted 2 of 3 documents",
        f"- criteria L1_a: pages 1 (empty 0); words {words}; characters dropped 0; text group A",
        f"- criteria L1_b: pages 1 (empty 0); words {words}; characters dropped 0; text group A",
    ]


def test_missing_file_is_reported(toy: Toy) -> None:
    """Reports the deleted document as not found."""
    printed = toy.printed.splitlines()

    assert "- criteria L2_c: file not found" in printed


def test_missing_file_makes_the_run_return_one(toy: Toy) -> None:
    """Returns 1 because one configured document is absent."""
    code = toy.code

    assert code == 1


def test_rows_hold_the_text(toy: Toy) -> None:
    """Writes the extracted text of each document to documents.csv."""
    words = [len(r["text"].split()) for r in toy.rows]

    assert words == [make_synthetic.DOCUMENT_WORDS] * 2


@pytest.mark.parametrize(
    ("texts", "expected"),
    [(["a b", "a  b\n", "c"], ["A", "A", "B"]), (["x", "y"], ["A", "B"])],
    ids=["whitespace-ignored", "different"],
)
def test_group_letters_compare_normalised_text(texts: list[str], expected: list[str]) -> None:
    """Compares texts with whitespace runs collapsed."""
    documents = [Document(kind="k", set_id="s", source_file="f", pages=1, empty_pages=0, words=1,
                          dropped_chars=0, text_group="", text=t) for t in texts]

    grouped = extract_documents.group_letters(documents)

    assert [d.text_group for d in grouped] == expected


# Cells written column by column, as a table's PDF stores them.
TABLE = (b"BT /F1 10 Tf 1 0 0 1 50 150 Tm (A) Tj ET BT /F1 10 Tf 1 0 0 1 50 130 Tm (good) Tj ET "
         b"BT /F1 10 Tf 1 0 0 1 200 150 Tm (B) Tj ET BT /F1 10 Tf 1 0 0 1 200 130 Tm (fair) Tj ET ")
SIDEWAYS_LABEL = b"BT /F1 10 Tf 0 1 -1 0 20 50 Tm (TASK) Tj ET "


@pytest.mark.parametrize(
    ("content", "expected_dropped"),
    [(TABLE, "0"), (TABLE + SIDEWAYS_LABEL, "4")],
    ids=["no-sideways-text", "sideways-label"],
)
def test_table_rows_stay_together_with_sideways_text_counted(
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

    row = read_rows(tmp_path / "documents.csv")[0]
    lines = [line for line in row["text"].splitlines() if line]
    assert [line.split() for line in lines] == [["A", "B"], ["good", "fair"]]
    assert lines[0].index("B") == lines[1].index("fair")
    assert row["dropped_chars"] == expected_dropped
