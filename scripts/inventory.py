"""Privacy-safe inventory of a data folder (run this ON THE SERVER).

Lists every file and profiles every xlsx sheet WITHOUT printing cell contents:
- files: relative path, extension, size, pages (pdf, if `pdfinfo` exists),
  optionally the number of files per folder whose name matches a pattern
- xlsx sheets: rows, columns, header names, row fill colours
- xlsx columns: type, missing, number of distinct values, and only for
  non-ID numeric columns: min/max and (if <= 12 distinct) value counts

Text cells are never printed, only their count and length. ID-like columns
(rater, tester, candidate, name, country, centre, ...) get counts only.
Long header cells (possible text in row 1) are replaced by "<text, N chars>".
E-mail addresses and digit runs of 5+ digits in sheet and column names are masked.

File and folder names are pseudonymised in the printed summary by default
(D01/F001.pdf, ...); the mapping to the real names is only in files.csv,
which stays on the server. Use --real-names to print the real names.

Usage (on the data server; data-specific patterns are passed as options,
so nothing about the private data's layout lives in this public repo):
    python scripts/inventory.py <data_dir> --out outputs/inventory \
        [--file-pattern REGEX] [--count-equal COLUMN=VALUE ...] [--real-names]

Writes files.csv, sheets.csv, columns.csv to --out and prints a summary.
Needs openpyxl for xlsx profiling; without it, xlsx files are only listed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import re
import shutil
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

MAX_HEADER_LEN = 40
MAX_VALUE_COUNTS = 12
ID_LIKE = re.compile(
    r"tester|rater|pr[uü]fer|candidate|kandidat|teilnehm|name|mail|country|land|"
    r"centre|center|zentrum|institut|birth|geburt|address|adresse|phone|telefon|"
    r"(^|_|\s)id($|_|\s)",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONG_NUMBER = re.compile(r"\d{5,}")


@dataclass
class FileInfo:
    path: str
    folder: str
    ext: str
    size_kb: float
    pages: int | None = None
    matches_pattern: bool = False
    display: str = ""  # pseudonym shown in the summary, e.g. D01/F001.pdf
    folder_display: str = ""


@dataclass
class SheetInfo:
    file: str
    sheet: str
    n_rows: int  # data rows, header excluded
    n_cols: int
    header: str  # " | "-joined, sanitised
    fill_counts: str  # "FFFF0000:12; none:4988", first cell of each data row


@dataclass
class ColumnProfile:
    file: str
    sheet: str
    column: str
    kind: str  # empty / numeric / text / date / bool / mixed
    id_like: bool
    n_missing: int
    n_unique: int
    min: float | None = None
    max: float | None = None
    text_len_mean: float | None = None
    text_len_max: int | None = None
    value_counts: str = ""  # only numeric, non-ID, <= MAX_VALUE_COUNTS distinct
    count_equal: dict[str, int] = field(default_factory=dict)  # {"value": n_rows}


def mask_text(text: str) -> str:
    """Mask e-mail addresses and long digit runs (IDs); 4-digit years survive."""
    return LONG_NUMBER.sub("<num>", EMAIL.sub("<email>", text))


def safe_header(value: Any, index: int) -> str:
    """Return a column name that cannot leak a text cell from row 1."""
    if value is None or str(value).strip() == "":
        return f"<col{index + 1}>"
    text = str(value).strip().replace("\n", " ")
    if len(text) > MAX_HEADER_LEN:
        return f"<text, {len(text)} chars>"
    return mask_text(text)


def assign_display_names(files: list[FileInfo], real_names: bool = False) -> None:
    """Fill FileInfo.display / folder_display: pseudonyms unless real_names."""
    folders = sorted({f.folder for f in files})
    folder_ids = {d: d if real_names or d == "." else f"D{i:02d}"
                  for i, d in enumerate((d for d in folders if d != "."), start=1)}
    folder_ids.setdefault(".", ".")
    for folder in folders:
        in_folder = [f for f in files if f.folder == folder]
        for i, f in enumerate(in_folder, start=1):
            f.folder_display = folder_ids[folder]
            f.display = f.path if real_names else (
                f"F{i:03d}{f.ext}" if folder == "." else f"{folder_ids[folder]}/F{i:03d}{f.ext}")


def is_id_like(column: str) -> bool:
    return bool(ID_LIKE.search(column))


def value_kind(value: Any) -> str:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return "missing"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "numeric"
    if isinstance(value, (dt.datetime, dt.date, dt.time)):
        return "date"
    return "text"


def profile_column(file: str, sheet: str, column: str, values: list[Any],
                   count_values: Iterable[str] = ()) -> ColumnProfile:
    """Summarise one column; never stores text values.

    count_values: values (as given on the command line) whose row count is
    reported even for ID-like columns, e.g. a reference-rater code.
    """
    kinds = [value_kind(v) for v in values]
    present = [v for v, k in zip(values, kinds) if k != "missing"]
    present_kinds = {k for k in kinds if k != "missing"}
    kind = "empty" if not present_kinds else (
        present_kinds.pop() if len(present_kinds) == 1 else "mixed")
    id_like = is_id_like(column)
    prof = ColumnProfile(
        file=file, sheet=sheet, column=column, kind=kind, id_like=id_like,
        n_missing=len(values) - len(present),
        n_unique=len({str(v) for v in present}),
    )
    if kind == "numeric" and not id_like:
        nums = [float(v) for v in present]
        prof.min, prof.max = min(nums), max(nums)
        if prof.n_unique <= MAX_VALUE_COUNTS:
            counts = Counter(present)
            prof.value_counts = "; ".join(f"{k}:{counts[k]}" for k in sorted(counts))
    if kind in ("text", "mixed"):
        lengths = [len(str(v)) for v in present]
        prof.text_len_mean = round(sum(lengths) / len(lengths), 1)
        prof.text_len_max = max(lengths)
    for target in count_values:
        prof.count_equal[target] = sum(1 for v in present if _same_value(v, target))
    return prof


def _same_value(value: Any, target: str) -> bool:
    text = str(value).strip()
    if text == target:
        return True
    try:
        return float(text) == float(target)
    except ValueError:
        return False


def fill_key(cell: Any) -> str:
    fill = getattr(cell, "fill", None)
    color = getattr(getattr(fill, "fgColor", None), "rgb", None)
    if not getattr(fill, "fill_type", None) or not isinstance(color, str):
        return "none"
    return color


def profile_xlsx(path: Path, rel: str, count_equal: dict[str, list[str]] | None = None,
                 ) -> tuple[list[SheetInfo], list[ColumnProfile]]:
    import openpyxl  # imported lazily so the file listing works without it

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    sheets: list[SheetInfo] = []
    columns: list[ColumnProfile] = []
    try:
        for ws in wb.worksheets:
            rows = ws.iter_rows()
            header_cells = next(rows, None)
            if header_cells is None:
                sheets.append(SheetInfo(rel, ws.title, 0, 0, "", ""))
                continue
            header = [safe_header(c.value, i) for i, c in enumerate(header_cells)]
            col_values: list[list[Any]] = [[] for _ in header]
            fills: Counter[str] = Counter()
            n_rows = 0
            for row in rows:
                if all(c.value is None for c in row):
                    continue
                n_rows += 1
                if row:
                    fills[fill_key(row[0])] += 1
                for i, cell in enumerate(row[: len(header)]):
                    col_values[i].append(cell.value)
            for vals in col_values:  # pad short rows
                vals.extend([None] * (n_rows - len(vals)))
            sheets.append(SheetInfo(
                rel, mask_text(ws.title), n_rows, len(header), " | ".join(header),
                "; ".join(f"{k}:{v}" for k, v in fills.most_common()),
            ))
            columns.extend(
                profile_column(rel, mask_text(ws.title), h, v, (count_equal or {}).get(h, ()))
                for h, v in zip(header, col_values))
    finally:
        wb.close()
    return sheets, columns


def pdf_pages(path: Path) -> int | None:
    if not shutil.which("pdfinfo"):
        return None
    try:
        out = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, timeout=30).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    match = re.search(r"^Pages:\s+(\d+)", out, re.MULTILINE)
    return int(match.group(1)) if match else None


def scan_files(root: Path, file_pattern: re.Pattern[str] | None = None) -> list[FileInfo]:
    infos = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name.startswith(("~$", ".")):  # Office lock files, hidden files
            continue
        rel = path.relative_to(root)
        ext = path.suffix.lower()
        infos.append(FileInfo(
            path=str(rel), folder=str(rel.parent), ext=ext,
            size_kb=round(path.stat().st_size / 1024, 1),
            pages=pdf_pages(path) if ext == ".pdf" else None,
            matches_pattern=bool(file_pattern and file_pattern.search(path.stem)),
        ))
    return infos


def write_csv(path: Path, rows: Iterable[Any]) -> None:
    dicts = [asdict(r) for r in rows]
    if not dicts:
        path.write_text("")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(dicts[0]))
        writer.writeheader()
        writer.writerows(dicts)


def summary(files: list[FileInfo], sheets: list[SheetInfo], columns: list[ColumnProfile],
            skipped: list[str], pseudonymised: bool = True) -> str:
    shown = {f.path: f.display or f.path for f in files}
    lines = [f"# Inventory: {len(files)} files, {len(sheets)} xlsx sheets"]
    if pseudonymised:
        lines.append("(file and folder names pseudonymised; real names only in files.csv)")
    lines.append("")
    lines.append("## Files by extension")
    for ext, n in Counter(f.ext or "<none>" for f in files).most_common():
        lines.append(f"- {ext}: {n}")
    lines += ["", "## Per folder (files / files matching --file-pattern / xlsx)"]
    for folder in sorted({f.folder for f in files}):
        fs = [f for f in files if f.folder == folder]
        lines.append(f"- {fs[0].folder_display or folder}: {len(fs)} / "
                     f"{sum(f.matches_pattern for f in fs)} / {sum(f.ext == '.xlsx' for f in fs)}")
    lines += ["", "## xlsx sheets (rows x cols; fill colours of data rows)"]
    for s in sheets:
        lines.append(f"- {shown[s.file]} [{s.sheet}]: {s.n_rows} x {s.n_cols}; fills: {s.fill_counts}")
        lines.append(f"    columns: {s.header}")
    counted = [c for c in columns if c.count_equal]
    if counted:
        lines += ["", "## Rows per --count-equal value"]
        lines += [f"- {shown[c.file]} [{c.sheet}] {c.column}: "
                  + "; ".join(f"={k}: {n}" for k, n in c.count_equal.items()) for c in counted]
    if skipped:
        lines += ["", "## Not profiled"] + [f"- {s}" for s in skipped]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="data folder to inventory")
    ap.add_argument("--out", type=Path, default=Path("outputs/inventory"),
                    help="where to write files/sheets/columns CSVs (keep it on the server)")
    ap.add_argument("--file-pattern", help="regex on file names; matches are counted per folder")
    ap.add_argument("--count-equal", action="append", default=[], metavar="COLUMN=VALUE",
                    help="count rows where COLUMN equals VALUE (repeatable)")
    ap.add_argument("--real-names", action="store_true",
                    help="print real file/folder names instead of pseudonyms")
    args = ap.parse_args(argv)
    if not args.root.is_dir():
        ap.error(f"not a directory: {args.root}")
    count_equal: dict[str, list[str]] = {}
    for item in args.count_equal:
        col, sep, val = item.partition("=")
        if not sep:
            ap.error(f"--count-equal needs COLUMN=VALUE, got {item!r}")
        count_equal.setdefault(col.strip(), []).append(val.strip())
    file_pattern = re.compile(args.file_pattern, re.IGNORECASE) if args.file_pattern else None
    args.out.mkdir(parents=True, exist_ok=True)

    files = scan_files(args.root, file_pattern)
    assign_display_names(files, args.real_names)
    sheets: list[SheetInfo] = []
    columns: list[ColumnProfile] = []
    skipped: list[str] = []
    try:
        import openpyxl  # noqa: F401
        have_openpyxl = True
    except ImportError:
        have_openpyxl = False
        skipped.append("all .xlsx (openpyxl not installed)")
    for f in files:
        if f.ext == ".xlsx" and have_openpyxl:
            try:
                s, c = profile_xlsx(args.root / f.path, f.path, count_equal)
            except Exception as exc:  # keep going; report the error type only
                skipped.append(f"{f.display} ({type(exc).__name__})")
                continue
            sheets += s
            columns += c
        elif f.ext in (".xls", ".xlsm", ".csv", ".docx", ".doc"):
            skipped.append(f"{f.display} (type {f.ext} listed only)")

    write_csv(args.out / "files.csv", files)
    write_csv(args.out / "sheets.csv", sheets)
    write_csv(args.out / "columns.csv", columns)
    print(summary(files, sheets, columns, skipped, pseudonymised=not args.real_names))
    print(f"\nCSVs written to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
