"""Tests for german_essay_scoring.inventory, above all that cell contents, ids and names never leak."""

import contextlib
import io
import zipfile
from pathlib import Path

import openpyxl
import pytest
from openpyxl.styles import PatternFill

from german_essay_scoring.inventory import docx_text, fmt_count, main, mask_text, pdf_facts, safe_header, value_shape
from german_essay_scoring.make_synthetic import write_text_pdf

A_RATER_ID = 4711
A_CENTRE = "Centre_Muenchen_Nord"
AN_ESSAY = "Liebe Anna, ich schreibe dir wegen SECRETTOKEN42 aus Berlin."
A_PERSONAL_FOLDER = "Max_Mustermann"
A_LONG_ID_IN_SHEET_NAME = "ratings 9876543"
AN_EMAIL_HEADER = "a.b@example.de"
REFERENCE_FILL = "FFFFFF00"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, "<empty>"),
        (5, "<int>"),
        (2.0, "<int>"),
        (2.5, "<float>"),
        ("B1w_Example3.2: Text", "A9a_Aa9.9: Aa"),
        ("Erfüllung", "Aa"),
    ],
    ids=["none", "int", "integral-float", "float", "code-label", "umlaut-word"],
)
def test_value_shape_keeps_format_only(value: object, expected: str) -> None:
    """Maps a value to a type tag or to runs of character classes."""
    shape = value_shape(value)

    assert shape == expected


@pytest.mark.parametrize(("n", "expected"), [(0, "0"), (4, "<5"), (5, "5")], ids=["zero", "small", "five"])
def test_fmt_count_hides_small_counts(n: int, expected: str) -> None:
    """Prints counts from 1 to 4 as '<5'."""
    text = fmt_count(n)

    assert text == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Daten 2014", "Daten 2014"), ("ID 1234567", "ID <num>"), ("max.muster@example.de", "<email>")],
    ids=["year-stays", "long-number", "email"],
)
def test_mask_text_hides_ids_and_emails(text: str, expected: str) -> None:
    """Masks e-mail addresses and digit runs of five or more."""
    masked = mask_text(text)

    assert masked == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [("rater_id", "rater_id"), (None, "<col3>"), ("x" * 50, "<text, 50 chars>")],
    ids=["name", "empty", "long-text"],
)
def test_safe_header_hides_long_text(value: object, expected: str) -> None:
    """Keeps short names, numbers empty cells and hides long text in row 1."""
    header = safe_header(value, 2)

    assert header == expected


def build_data(root: Path) -> None:
    """Writes a rating sheet with a reference rater and a small lookup sheet under root."""
    folder = root / A_PERSONAL_FOLDER
    folder.mkdir(parents=True)
    (folder / "text_01.pdf").write_bytes(b"%PDF-1.4")  # damaged: a header without a body
    wb = openpyxl.Workbook()
    ws = wb.worksheets[0]
    ws.title = A_LONG_ID_IN_SHEET_NAME
    ws.append(["rater_id", "centre", "criterion", "score", AN_EMAIL_HEADER])
    rows = [[rater, A_CENTRE, criterion, 20 if rater == 0 else 10, AN_ESSAY]
            for rater in [0, A_RATER_ID, 12, 13, 14, 15] for criterion in [101, 102]]
    for row in rows:
        ws.append(row)
    ws["A2"].fill = PatternFill("solid", fgColor=REFERENCE_FILL)
    ws["A3"].fill = PatternFill("solid", fgColor=REFERENCE_FILL)
    lookup = wb.create_sheet("scale")
    lookup.append(["scale", "code", "points"])
    lookup.append(["S1", 10, 5])
    wb.save(folder / "scores.xlsx")


def run_inventory(root: Path, out: Path, *extra: str) -> str:
    """Runs the script's entry point and returns what it printed."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        main([str(root), "--out", str(out), "--code-columns", "criterion", "--score-columns", "score",
              "--reference-value", "0", "--dump-max-rows", "5", "--file-pattern", r"text_\d+", *extra])
    return buffer.getvalue()


@pytest.fixture(scope="module")
def outputs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Runs the inventory with and without --real-names; returns the printed reports and files.csv."""
    root = tmp_path_factory.mktemp("data")
    out = tmp_path_factory.mktemp("out")
    build_data(root)
    pseudonymised = run_inventory(root, out)
    files_csv = (out / "files.csv").read_text(encoding="utf-8")
    report_txt = (out / "report.txt").read_text(encoding="utf-8")
    real = run_inventory(root, out, "--real-names")
    return {"printed": pseudonymised, "report_txt": report_txt, "files_csv": files_csv, "real": real}


@pytest.mark.parametrize(
    "secret",
    ["SECRETTOKEN42", "Anna", str(A_RATER_ID), A_CENTRE],
    ids=["essay-token", "essay-name", "rater-id", "centre"],
)
def test_report_never_contains_cell_contents_or_ids(outputs: dict[str, str], secret: str) -> None:
    """Keeps essay text, rater ids and centre names out of every report."""
    assert secret not in outputs["printed"] + outputs["real"]


@pytest.mark.parametrize(
    "secret",
    [A_PERSONAL_FOLDER, "scores.xlsx", "9876543", "example.de"],
    ids=["folder-name", "file-name", "long-number", "email"],
)
def test_pseudonymised_report_hides_names(outputs: dict[str, str], secret: str) -> None:
    """Keeps file names, folder names, long numbers and e-mails out of the default report."""
    assert secret not in outputs["printed"]


@pytest.mark.parametrize(
    "expected",
    [
        "D01: 2 / 1 / 1 / 1 / ?",  # per-folder counts; the damaged PDF's text layer is unknown
        "[ratings <num>] 12 rows x 5 cols; fills: none:10; FFFFFF00:<5",
        "values: 101:6; 102:6",  # code column with counts
        "values: 10, 20",  # score column: distinct values only
        "rows ==0: <5 (fills: FFFFFF00:<5)",  # reference rows and their colour
        "distinct=6; rows per value min/median/max=2/2/2",  # id column: counts only
        "S1\t10\t5",  # small sheet without id column is dumped
        "- <email> (id",  # e-mail in a header is masked and treated as an id column
    ],
    ids=["folder-counts", "sheet-line", "codes", "scores", "reference", "id-design", "lookup-dump", "email-header"],
)
def test_report_shows_formats_and_design(outputs: dict[str, str], expected: str) -> None:
    """Reports folder counts, codes, score values, reference rows, id design and code books."""
    assert expected in outputs["printed"]


def test_report_txt_matches_printed_report(outputs: dict[str, str]) -> None:
    """Saves the same report that it prints."""
    assert outputs["report_txt"].strip() in outputs["printed"]


def test_files_csv_keeps_the_real_names(outputs: dict[str, str]) -> None:
    """Writes the mapping from pseudonyms to real names to files.csv."""
    assert f"{A_PERSONAL_FOLDER}/scores.xlsx" in outputs["files_csv"]


def test_real_names_option_prints_real_names(outputs: dict[str, str]) -> None:
    """Prints real file names with --real-names."""
    assert f"{A_PERSONAL_FOLDER}/scores.xlsx" in outputs["real"]


def test_docx_text_reads_paragraphs_and_tables(tmp_path: Path) -> None:
    """Extracts paragraph text and table rows from a .docx file."""
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    xml = (f"<w:document {ns}><w:body>"
           "<w:p><w:r><w:t>Hinweis</w:t></w:r></w:p>"
           "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>a</w:t></w:r></w:p></w:tc>"
           "<w:tc><w:p><w:r><w:t>b</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
           "</w:body></w:document>")
    path = tmp_path / "notes.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)

    lines = docx_text(path)

    assert lines == ["Hinweis", "a | b"]


def test_pdf_facts_counts_pages_and_first_page_text(tmp_path: Path) -> None:
    """Returns the page count and the characters of page 1's text layer."""
    pdf = tmp_path / "a.pdf"
    write_text_pdf(pdf, ["abc def"])

    facts = pdf_facts(pdf)

    assert facts == (1, len("abc def"))


def test_pdf_facts_of_a_damaged_pdf_are_unknown(tmp_path: Path) -> None:
    """Returns (None, None) for a file pypdf cannot read."""
    pdf = tmp_path / "broken.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    facts = pdf_facts(pdf)

    assert facts == (None, None)
