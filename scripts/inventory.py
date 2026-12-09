"""Prints a privacy-safe inventory and format probe of a data folder (run on the server).

One run reads the folder (read only) and prints one report:
- files: count per extension and per folder, pages and text layer of PDFs;
- xlsx sheets: rows, columns, header, fill colours of the data rows;
- xlsx columns, by role:
  - id (name matches ID_LIKE): distinct count, rows per value (min/median/max),
    rows equal to --reference-value and their fill colours;
  - score (in --score-columns): the distinct values, without counts;
  - code (in --code-columns): values with counts, or shapes if more than MAX_CODES;
  - other: numbers as min/max/distinct, text as value shapes.

A value shape replaces upper-case runs by "A", lower-case runs by "a" and digit
runs by "9" ("B1w_Example3.2: Text" -> "A9a_Aa9.9: Aa"). Counts below MIN_COUNT
print as "<5". E-mail addresses and runs of 5+ digits in names are masked.
File and folder names are pseudonymised (D01/F001.xlsx) unless --real-names;
the mapping is in <out>/files.csv, which stays on the server.

Options that print real content, for files without personal data only:
--dump-max-rows N (whole sheets with at most N rows and no id column),
--docx-text (text of .docx files). Read the report before you share it.

Usage:
    python scripts/inventory.py <data_dir> --out outputs/inventory \\
        [--code-columns A,B] [--score-columns C] [--reference-value 0] \\
        [--file-pattern REGEX] [--dump-max-rows 100] [--docx-text] [--real-names]

The report is printed and saved as <out>/report.txt.
"""

import argparse
import csv
import datetime as dt
import re
import shutil
import statistics
import subprocess
import sys
import zipfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from xml.etree import ElementTree

MAX_HEADER_LEN = 40
MIN_COUNT = 5
MAX_CODES = 80
MAX_SHAPES = 12
MAX_SHAPE_LEN = 60
MIN_TEXT_LAYER_CHARS = 50
ID_LIKE = re.compile(
    r"tester|rater|pr[uü]fer|candidate|kandidat|teilnehm|name|mail|country|land|"
    r"centre|center|zentrum|institut|birth|geburt|address|adresse|phone|telefon|"
    r"(^|_|\s)id($|_|\s)",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONG_NUMBER = re.compile(r"\d{5,}")
WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class Role(StrEnum):
    """Role of a column, which decides what the report may print about it."""

    ID = "id"
    SCORE = "score"
    CODE = "code"
    OTHER = "other"


@dataclass(frozen=True, kw_only=True)
class Options:
    """Holds the command-line settings that shape the report."""

    code_columns: frozenset[str] = frozenset()
    score_columns: frozenset[str] = frozenset()
    reference_value: str | None = None
    file_pattern: re.Pattern[str] | None = None
    dump_max_rows: int = 0
    docx_text: bool = False
    real_names: bool = False


@dataclass(frozen=True, kw_only=True)
class FileInfo:
    """Holds one file's real path, its displayed name and file-level facts."""

    path: str
    folder: str
    ext: str
    size_kb: float
    display: str = ""
    folder_display: str = ""
    pages: int | None = None
    text_chars: int | None = None
    matches_pattern: bool = False


@dataclass(frozen=True, kw_only=True)
class Sheet:
    """Holds one sheet: sanitised header, data rows and each row's fill colour."""

    title: str
    header: list[str]
    rows: list[list[object]]
    fills: list[str]


# --- masking and formatting -------------------------------------------------

def mask_text(text: str) -> str:
    """Masks e-mail addresses and runs of 5+ digits; 4-digit years stay."""
    return LONG_NUMBER.sub("<num>", EMAIL.sub("<email>", text))


def safe_header(value: object, index: int) -> str:
    """Returns a column name that cannot leak a text cell from row 1.

    Args:
        value: The header cell's value.
        index: The column's 0-based position.

    Returns:
        "<colN>" for an empty cell, "<text, N chars>" for a long one, else the masked text.
    """
    if value is None or str(value).strip() == "":
        return f"<col{index + 1}>"
    text = str(value).strip().replace("\n", " ")
    if len(text) > MAX_HEADER_LEN:
        return f"<text, {len(text)} chars>"
    return mask_text(text)


def fmt_count(n: int) -> str:
    """Formats a count, printing counts from 1 to MIN_COUNT - 1 as "<5"."""
    return f"<{MIN_COUNT}" if 0 < n < MIN_COUNT else str(n)


def value_shape(value: object) -> str:
    """Maps a value to a type tag, or text to its runs of character classes.

    Args:
        value: A cell value.

    Returns:
        "<empty>", "<int>", "<float>", "<date>" or "<bool>" for non-text values;
        for text, runs of upper-case, lower-case and digits as "A", "a", "9".
    """
    match value:
        case None:
            return "<empty>"
        case bool():
            return "<bool>"
        case int():
            return "<int>"
        case float():
            return "<int>" if value.is_integer() else "<float>"
        case dt.date() | dt.time():
            return "<date>"
    out: list[str] = []
    for ch in str(value):
        cls = "9" if ch.isdigit() else ("A" if ch.isupper() else "a") if ch.isalpha() else ch
        if not (out and out[-1] == cls and cls in "9Aa"):
            out.append(cls)
    shape = "".join(out)
    return shape if len(shape) <= MAX_SHAPE_LEN else shape[:MAX_SHAPE_LEN] + "…"


def sort_key(text: str) -> tuple[int, float, str]:
    """Sorts numbers numerically before other text."""
    try:
        return (0, float(text), "")
    except ValueError:
        return (1, 0.0, text)


def same_value(value: object, target: str) -> bool:
    """Tells whether a cell equals a target given as text, comparing numbers numerically."""
    text = str(value).strip()
    if text == target:
        return True
    try:
        return float(text) == float(target)
    except ValueError:
        return False


# --- column descriptions ----------------------------------------------------

def column_role(name: str, options: Options) -> Role:
    """Returns a column's role from its name and the command-line column lists."""
    if ID_LIKE.search(name):
        return Role.ID
    if name in options.score_columns:
        return Role.SCORE
    if name in options.code_columns:
        return Role.CODE
    return Role.OTHER


def shapes_line(values: list[object]) -> str:
    """Summarises values as their most common shapes with suppressed counts."""
    counts = Counter(value_shape(v) for v in values)
    parts = [f"{s!r}:{fmt_count(n)}" for s, n in counts.most_common(MAX_SHAPES)]
    rest = len(counts) - MAX_SHAPES
    return "; ".join(parts) + (f"; (+{rest} more shapes)" if rest > 0 else "")


def describe_id(values: list[object], fills: list[str], reference: str | None) -> str:
    """Describes an id column by counts only."""
    present = [v for v in values if v is not None]
    sizes = sorted(Counter(str(v) for v in present).values())
    if not sizes:
        return "empty"
    text = (f"distinct={len(sizes)}; rows per value min/median/max="
            f"{sizes[0]}/{statistics.median(sizes):g}/{sizes[-1]}")
    if reference is not None:
        ref_fills = Counter(f for v, f in zip(values, fills) if v is not None and same_value(v, reference))
        text += f"; rows =={reference}: {fmt_count(sum(ref_fills.values()))}"
        if ref_fills:
            text += " (fills: " + "; ".join(f"{k}:{fmt_count(n)}" for k, n in ref_fills.most_common()) + ")"
    return f"{text}; shapes: {shapes_line(present)}"


def describe_score(values: list[object]) -> str:
    """Describes a score column by its distinct values, without counts."""
    distinct = {str(v) for v in values if v is not None}
    if len(distinct) > MAX_CODES:
        return f"distinct={len(distinct)} (more than {MAX_CODES}); shapes: {shapes_line(list(distinct))}"
    return "values: " + ", ".join(sorted(distinct, key=sort_key))


def describe_code(values: list[object]) -> str:
    """Describes a code column by values and counts, or by shapes when there are many."""
    counts = Counter(mask_text(str(v)) for v in values if v is not None)
    if len(counts) > MAX_CODES:
        return f"distinct={len(counts)} (more than {MAX_CODES}); shapes: {shapes_line(values)}"
    return "values: " + "; ".join(f"{k}:{fmt_count(counts[k])}" for k in sorted(counts, key=sort_key))


def describe_other(values: list[object]) -> str:
    """Describes any other column: numbers by min/max/distinct, else by shapes."""
    present = [v for v in values if v is not None]
    numbers = [v for v in present if isinstance(v, int | float) and not isinstance(v, bool)]
    if present and len(numbers) == len(present):
        return f"numeric; min={min(numbers):g}; max={max(numbers):g}; distinct={len(set(numbers))}"
    return shapes_line(present)


DESCRIBERS = {Role.SCORE: describe_score, Role.CODE: describe_code, Role.OTHER: describe_other}


def describe_sheet(sheet: Sheet, options: Options) -> list[str]:
    """Returns the report lines for one sheet."""
    fills = "; ".join(f"{k}:{fmt_count(n)}" for k, n in Counter(sheet.fills).most_common())
    lines = [f"  [{sheet.title}] {len(sheet.rows)} rows x {len(sheet.header)} cols; fills: {fills}"]
    roles = [column_role(h, options) for h in sheet.header]
    for i, (name, role) in enumerate(zip(sheet.header, roles)):
        values = [row[i] for row in sheet.rows]
        detail = (describe_id(values, sheet.fills, options.reference_value) if role is Role.ID
                  else DESCRIBERS[role](values))
        missing = sum(v is None for v in values)
        lines.append(f"    - {name} ({role}, missing={fmt_count(missing)}): {detail}")
    if 0 < len(sheet.rows) <= options.dump_max_rows and Role.ID not in roles:
        lines.append("    dump (tab-separated):")
        lines.append("      " + "\t".join(sheet.header))
        lines += ["      " + "\t".join("" if v is None else mask_text(str(v)) for v in row)
                  for row in sheet.rows]
    return lines


# --- reading files ------------------------------------------------------------

def fill_key(cell: object) -> str:
    """Returns a cell's solid fill colour as ARGB text, or "none"."""
    fill = getattr(cell, "fill", None)
    color = getattr(getattr(fill, "fgColor", None), "rgb", None)
    if not getattr(fill, "fill_type", None) or not isinstance(color, str):
        return "none"
    return color


def read_sheets(path: Path) -> list[Sheet]:
    """Reads every sheet of a workbook, read-only, skipping empty rows."""
    import openpyxl  # lazy: the file listing works without it

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets = []
    try:
        for ws in wb.worksheets:
            rows_iter = ws.iter_rows()
            header_cells = next(rows_iter, None) or ()
            header = [safe_header(c.value, i) for i, c in enumerate(header_cells)]
            rows, fills = [], []
            for row in rows_iter:
                if all(c.value is None for c in row):
                    continue
                values = [c.value for c in row[: len(header)]]
                rows.append(values + [None] * (len(header) - len(values)))
                fills.append(fill_key(row[0]) if row else "none")
            sheets.append(Sheet(title=mask_text(ws.title), header=header, rows=rows, fills=fills))
    finally:
        wb.close()
    return sheets


def run_tool(args: list[str]) -> str | None:
    """Runs a command-line tool if installed and returns its stdout, else None."""
    if not shutil.which(args[0]):
        return None
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=30, check=False).stdout
    except (subprocess.SubprocessError, OSError):
        return None


def pdf_facts(path: Path) -> tuple[int | None, int | None]:
    """Returns a PDF's page count and the character count of page 1's text layer."""
    info = run_tool(["pdfinfo", str(path)])
    match = re.search(r"^Pages:\s+(\d+)", info or "", re.MULTILINE)
    text = run_tool(["pdftotext", "-l", "1", str(path), "-"])
    return (int(match.group(1)) if match else None, None if text is None else len(text.strip()))


def docx_text(path: Path) -> list[str]:
    """Extracts paragraphs and table rows of a .docx file as text lines."""
    with zipfile.ZipFile(path) as zf:
        root = ElementTree.fromstring(zf.read("word/document.xml"))
    body = root.find(f"{WORD_NS}body")
    lines: list[str] = []
    for block in body if body is not None else []:
        if block.tag == f"{WORD_NS}p":
            text = "".join(t.text or "" for t in block.iter(f"{WORD_NS}t")).strip()
            if text:
                lines.append(text)
        elif block.tag == f"{WORD_NS}tbl":
            for tr in block.iter(f"{WORD_NS}tr"):
                cells = ["".join(t.text or "" for t in tc.iter(f"{WORD_NS}t")).strip()
                         for tc in tr.iter(f"{WORD_NS}tc")]
                lines.append(" | ".join(cells))
    return lines


def scan_files(root: Path, options: Options) -> list[FileInfo]:
    """Lists the files under root with size, PDF facts and display names."""
    infos = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name.startswith(("~$", ".")):  # Office lock files, hidden files
            continue
        rel = path.relative_to(root)
        ext = path.suffix.lower()
        pages, chars = pdf_facts(path) if ext == ".pdf" else (None, None)
        infos.append(FileInfo(
            path=str(rel), folder=str(rel.parent), ext=ext,
            size_kb=round(path.stat().st_size / 1024, 1), pages=pages, text_chars=chars,
            matches_pattern=bool(options.file_pattern and options.file_pattern.search(path.stem)),
        ))
    return assign_display_names(infos, real_names=options.real_names)


def assign_display_names(files: list[FileInfo], *, real_names: bool) -> list[FileInfo]:
    """Returns the files with display names: pseudonyms (D01/F001.ext) unless real_names."""
    others = sorted({f.folder for f in files} - {"."})
    folder_ids = {".": "."} | {d: d if real_names else f"D{i:02d}" for i, d in enumerate(others, start=1)}
    counters: Counter[str] = Counter()
    named = []
    for f in files:
        counters[f.folder] += 1
        pseudonym = f"F{counters[f.folder]:03d}{f.ext}"
        if f.folder != ".":
            pseudonym = f"{folder_ids[f.folder]}/{pseudonym}"
        named.append(replace(f, display=f.path if real_names else pseudonym,
                             folder_display=folder_ids[f.folder]))
    return named


# --- report -----------------------------------------------------------------------

def files_section(files: list[FileInfo], options: Options) -> list[str]:
    """Returns the per-extension and per-folder counts."""
    lines = ["## Files by extension"]
    lines += [f"- {ext}: {n}" for ext, n in Counter(f.ext or "<none>" for f in files).most_common()]
    lines += ["", "## Per folder (files / matching --file-pattern / xlsx / pdf / pdf with text layer)"]
    for folder in sorted({f.folder for f in files}):
        fs = [f for f in files if f.folder == folder]
        pdfs = [f for f in fs if f.ext == ".pdf"]
        with_text = sum(1 for f in pdfs if (f.text_chars or 0) > MIN_TEXT_LAYER_CHARS)
        text_info = str(with_text) if any(f.text_chars is not None for f in pdfs) else "?"
        lines.append(f"- {fs[0].folder_display}: {len(fs)} / {sum(f.matches_pattern for f in fs)} / "
                     f"{sum(f.ext == '.xlsx' for f in fs)} / {len(pdfs)} / {text_info}")
    if options.real_names:
        lines += ["", "## File names"]
        lines += [f"- {f.display} ({f.size_kb:g} KB" + (f", {f.pages} p." if f.pages else "") + ")"
                  for f in files]
    return lines


def xlsx_section(root: Path, files: list[FileInfo], options: Options) -> list[str]:
    """Returns the sheet and column descriptions of every xlsx file."""
    lines = ["## xlsx"]
    for f in (f for f in files if f.ext == ".xlsx"):
        lines.append(f"- {f.display}")
        try:
            sheets = read_sheets(root / f.path)
        except Exception as exc:  # noqa: BLE001  # report the type only and go on
            lines.append(f"  error: {type(exc).__name__}")
            continue
        for sheet in sheets:
            lines += describe_sheet(sheet, options)
    return lines


def docx_section(root: Path, files: list[FileInfo]) -> list[str]:
    """Returns the text of every .docx file."""
    lines = ["## docx text"]
    for f in (f for f in files if f.ext == ".docx"):
        lines += [f"### {f.display}"] + docx_text(root / f.path)
    return lines


def build_report(root: Path, files: list[FileInfo], options: Options) -> str:
    """Builds the whole report."""
    title = f"# Inventory: {len(files)} files"
    if not options.real_names:
        title += " (names pseudonymised; real names only in files.csv)"
    sections = [[title], files_section(files, options), xlsx_section(root, files, options)]
    skipped = [f"- {f.display} ({f.ext} listed only)" for f in files
               if f.ext in (".xls", ".xlsm", ".csv", ".doc") or (f.ext == ".docx" and not options.docx_text)]
    if skipped:
        sections.append(["## Not profiled", *skipped])
    if options.docx_text:
        sections.append(docx_section(root, files))
    return "\n\n".join("\n".join(s) for s in sections)


def write_files_csv(path: Path, files: list[FileInfo]) -> None:
    """Writes the file list with real and displayed names."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(files[0])) if files else ["path"])
        writer.writeheader()
        writer.writerows(asdict(f) for f in files)


def parse_args(argv: Sequence[str] | None) -> tuple[Path, Path, Options]:
    """Parses the command line into data root, output folder and options."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="data folder to inventory (read only)")
    ap.add_argument("--out", type=Path, default=Path("outputs/inventory"),
                    help="folder for report.txt and files.csv (keep it on the server)")
    ap.add_argument("--code-columns", default="", help="comma-separated columns whose values are codes")
    ap.add_argument("--score-columns", default="", help="comma-separated columns holding scores")
    ap.add_argument("--reference-value", help="value of an id column that marks reference rows")
    ap.add_argument("--file-pattern", help="regex on file names; matches are counted per folder")
    ap.add_argument("--dump-max-rows", type=int, default=0,
                    help="print whole sheets up to this many rows if they have no id column")
    ap.add_argument("--docx-text", action="store_true", help="print the text of .docx files")
    ap.add_argument("--real-names", action="store_true", help="print real file and folder names")
    args = ap.parse_args(argv)
    if not args.root.is_dir():
        ap.error(f"not a directory: {args.root}")
    options = Options(
        code_columns=frozenset(c.strip() for c in args.code_columns.split(",") if c.strip()),
        score_columns=frozenset(c.strip() for c in args.score_columns.split(",") if c.strip()),
        reference_value=args.reference_value,
        file_pattern=re.compile(args.file_pattern, re.IGNORECASE) if args.file_pattern else None,
        dump_max_rows=args.dump_max_rows,
        docx_text=args.docx_text,
        real_names=args.real_names,
    )
    return args.root, args.out, options


def main(argv: Sequence[str] | None = None) -> int:
    """Scans the folder, prints the report and writes report.txt and files.csv."""
    root, out, options = parse_args(argv)
    files = scan_files(root, options)
    report = build_report(root, files, options)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.txt").write_text(report + "\n", encoding="utf-8")
    write_files_csv(out / "files.csv", files)
    print(report)
    print(f"\nSaved to {out}/report.txt (file-name map: {out}/files.csv)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
