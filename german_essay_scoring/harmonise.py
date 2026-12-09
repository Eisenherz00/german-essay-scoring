"""Harmonises rating workbooks of several layouts into one long table (run on the server).

Every layout detail (files, sheets, column names, criterion codes, scales, fill
colours, odd tokens) comes from the private TOML config; see
`german_essay_scoring.config.load_ratings` for its keys. Each output row is one
rating: rater x item x criterion.

Outputs, written to --out:
- ratings.csv with the fields of `Rating`;
- issues.csv with file, sheet row, column and issue type of every row that could
  not be read (the fields of `Issue`); it never holds cell values.
The printed summary holds counts only, so it is safe to share.

Usage:
    python -m german_essay_scoring.harmonise --config private/config.toml --root <data_dir> \\
        --out outputs/harmonised
"""

import argparse
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from german_essay_scoring.config import (
    FileSpec,
    Item,
    RatingLayout,
    Scale,
    canonical_id,
    load_config,
    require,
)
from german_essay_scoring.tables import columns_of, fill_of, write_records

TOLERANCE = 1e-9
MAX_SHOWN_HEADER = 40


class LayoutError(ValueError):
    """Signals that a workbook does not match its config entry (missing sheet or column)."""


class RowIssue(Exception):
    """Signals a row that cannot be harmonised; holds the issue type, the column and an off-scale score."""

    def __init__(self, kind: str, column: str = "", score: float | None = None) -> None:
        super().__init__(kind)
        self.kind = kind
        self.column = column
        self.score = score


@dataclass(frozen=True, kw_only=True)
class Rating:
    """Holds one harmonised rating; its fields are the columns of ratings.csv."""

    level: str
    year: int
    set_id: str
    task: int
    performance: int
    criterion: str
    rater_id: str
    attempt: int  # 1 for a rater's first rating of the item in the file, 2 for a repeat, ...
    is_reference: int  # 1 for the reference rater, else 0
    band: int  # 0-based band on the scale
    points: float
    scale: str
    flag: str
    country: str
    centre: str
    source_file: str
    source_row: int


@dataclass(frozen=True, kw_only=True)
class Issue:
    """Describes a row that could not be read, by position and type, never by value."""

    source_file: str
    source_row: int
    column: str
    issue: str
    task: int | None  # None when the row's item is unknown
    is_reference: int | None  # None when the row has no rater id


OUTPUT_COLUMNS = columns_of(Rating)
ISSUE_COLUMNS = columns_of(Issue)


# --- cell parsing -------------------------------------------------------------

def clean_text(value: object) -> str:
    """Returns a cell as text with non-breaking spaces turned into spaces and edges stripped."""
    return str(value).replace("\xa0", " ").strip()


def parse_optional_id(value: object, layout: RatingLayout) -> str:
    """Returns an optional id as canonical text, or "" when empty or a missing token."""
    if value is None or clean_text(value) in layout.missing_tokens:
        return ""
    return canonical_id(value)


def parse_number(value: object, layout: RatingLayout, column: str) -> float | None:
    """Parses a numeric cell, mapping zero tokens to 0 and missing tokens to None.

    Raises:
        RowIssue: If the cell is neither a number nor a known token.
    """
    if value is None:
        return None
    text = clean_text(value)
    if text == "" or text in layout.missing_tokens:
        return None
    if text in layout.zero_tokens:
        return 0.0
    try:
        return float(text.replace(",", "."))
    except ValueError as err:
        raise RowIssue("not_a_number", column) from err


def band_of(value: float, levels: tuple[float, ...], kind: str, column: str) -> int:
    """Returns the 0-based band whose level equals value.

    Raises:
        RowIssue: If value is not one of the levels.
    """
    for band, level in enumerate(levels):
        if abs(level - value) < TOLERANCE:
            return band
    raise RowIssue(kind, column, score=value)


# --- row harmonisation ----------------------------------------------------------

def resolve_item(cells: dict[str, object], spec: FileSpec, layout: RatingLayout) -> Item:
    """Finds the item a row rates, from the criterion code or the criterion text.

    Raises:
        RowIssue: If the code or text is missing, not a whole number, unknown or of another level.
    """
    if spec.criterion_source == "code":
        column = spec.columns["criterion_code"]
        code = parse_number(cells.get("criterion_code"), layout, column)
        if code is None or not code.is_integer():
            raise RowIssue("unknown_criterion_code", column)
        item = layout.code_items.get(int(code))
        if item is None or item.level != spec.level:
            raise RowIssue("unknown_criterion_code", column)
        return item
    text = clean_text(cells.get("criterion_text") or "")
    match = layout.text_pattern.match(text)
    if not match or match["criterion"] not in layout.criteria.get(spec.level, ()):
        raise RowIssue("unknown_criterion_text", spec.columns["criterion_text"])
    return Item(level=spec.level, task=int(match["task"]), performance=int(match["performance"]),
                criterion=match["criterion"])


def resolve_band(cells: dict[str, object], spec: FileSpec, scale: Scale, layout: RatingLayout) -> int:
    """Returns the band from the points column, else from the stored code; checks they agree.

    Raises:
        RowIssue: If no score is present, a value is off the scale, or points and code disagree.
    """
    band_points = band_code = None
    if "points" in spec.columns:
        points = parse_number(cells.get("points"), layout, spec.columns["points"])
        if points is not None:
            band_points = band_of(points, scale.points, "points_off_scale", spec.columns["points"])
    if "file_code" in spec.columns:
        code = parse_number(cells.get("file_code"), layout, spec.columns["file_code"])
        if code is not None:
            band_code = band_of(code, scale.file_codes, "code_off_scale", spec.columns["file_code"])
    if band_points is not None and band_code is not None and band_points != band_code:
        raise RowIssue("points_code_mismatch", spec.columns["points"])
    band = band_points if band_points is not None else band_code
    if band is None:
        raise RowIssue("missing_score", spec.columns.get("points", spec.columns.get("file_code", "")))
    return band


def harmonise_row(cells: dict[str, object], fill: str, spec: FileSpec, layout: RatingLayout,
                  number: int) -> Rating:
    """Turns sheet row `number` into a rating, counted as the rater's first attempt.

    Raises:
        RowIssue: If any part of the row cannot be read.
    """
    if cells.get("rater_id") is None or clean_text(cells["rater_id"]) == "":
        raise RowIssue("missing_rater_id", spec.columns["rater_id"])
    item = resolve_item(cells, spec, layout)
    scale_name = layout.scale_of.get((item.level, item.task, item.criterion))
    if scale_name is None:
        raise RowIssue("no_scale_for_item")
    scale = layout.scales[scale_name]
    band = resolve_band(cells, spec, scale, layout)
    if fill != "none" and fill not in layout.flags:
        raise RowIssue("unknown_fill")
    rater_id = canonical_id(cells["rater_id"])
    return Rating(
        level=item.level, year=spec.year, set_id=spec.set_id, task=item.task,
        performance=item.performance, criterion=item.criterion, rater_id=rater_id, attempt=1,
        is_reference=int(rater_id == layout.reference_id), band=band,
        points=scale.points[band], scale=scale.name, flag=layout.flags.get(fill, ""),
        country=parse_optional_id(cells.get("country"), layout),
        centre=parse_optional_id(cells.get("centre"), layout),
        source_file=spec.path, source_row=number,
    )


# --- workbook reading -------------------------------------------------------------

def normalise_header(value: object) -> str:
    """Returns a header name with every run of whitespace (line breaks, non-breaking spaces) as one space."""
    return " ".join(str(value).split()) if value is not None else ""


def shown_header(name: str) -> str:
    """Returns a header name for messages, hiding long cells that may hold data."""
    return name if len(name) <= MAX_SHOWN_HEADER else f"<text, {len(name)} chars>"


def column_positions(header: list[str], spec: FileSpec) -> dict[str, int]:
    """Maps each configured field to its column, comparing normalised names case-insensitively.

    Raises:
        LayoutError: If a configured column is missing; the message lists the sheet's header.
    """
    folded = [h.casefold() for h in header]
    positions = {}
    for field, name in spec.columns.items():
        wanted = normalise_header(name).casefold()
        if wanted not in folded:
            shown = " | ".join(shown_header(h) for h in header)
            raise LayoutError(f"no column for {field} ({name!r}); header: {shown}")
        positions[field] = folded.index(wanted)
    return positions


def iter_rows(path: Path, spec: FileSpec) -> Iterator[tuple[int, dict[str, object], str]]:
    """Yields (sheet row number, {field: value}, fill colour of the first cell) for each data row.

    Raises:
        LayoutError: If the sheet or a configured column is missing.
    """
    import openpyxl  # lazy: config parsing works without it

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if spec.sheet and spec.sheet not in wb.sheetnames:
            raise LayoutError(f"no sheet {spec.sheet!r}; sheets: {' | '.join(wb.sheetnames)}")
        ws = wb[spec.sheet] if spec.sheet else wb.worksheets[0]
        rows = ws.iter_rows()
        header = [normalise_header(c.value) for c in next(rows, ())]
        position = column_positions(header, spec)
        for number, row in enumerate(rows, start=2):
            if all(c.value is None for c in row):
                continue
            cells: dict[str, object] = {f: row[i].value if i < len(row) else None for f, i in position.items()}
            yield number, cells, fill_of(row[0]) if row else "none"
    finally:
        wb.close()


@dataclass(frozen=True, kw_only=True)
class FileResult:
    """Holds the harmonised rows and the issues of one file."""

    rows: list[Rating]
    issues: list[Issue]
    read: int
    off_scale: dict[str, set[float]]  # issue type -> score values not on the scale; printed, never saved


def issue_record(cells: dict[str, object], spec: FileSpec, layout: RatingLayout, number: int,
                 issue: RowIssue) -> Issue:
    """Describes a failed row by position, issue type, task and reference marker, never by value."""
    try:
        task: int | None = resolve_item(cells, spec, layout).task
    except RowIssue:
        task = None
    rater = cells.get("rater_id")
    is_reference = None if rater is None else int(canonical_id(rater) == layout.reference_id)
    return Issue(source_file=spec.path, source_row=number, column=issue.column,
                 issue=issue.kind, task=task, is_reference=is_reference)


def harmonise_file(root: Path, spec: FileSpec, layout: RatingLayout) -> FileResult:
    """Harmonises one workbook, numbering repeated ratings of the same rater and item as attempts."""
    rows: list[Rating] = []
    issues: list[Issue] = []
    read = 0
    off_scale: dict[str, set[float]] = defaultdict(set)
    attempts: Counter[tuple[str, int, int, str]] = Counter()
    for number, cells, fill in iter_rows(root / spec.path, spec):
        read += 1
        try:
            rating = harmonise_row(cells, fill, spec, layout, number)
        except RowIssue as issue:
            issues.append(issue_record(cells, spec, layout, number, issue))
            if issue.score is not None:
                off_scale[issue.kind].add(issue.score)
            continue
        key = (rating.rater_id, rating.task, rating.performance, rating.criterion)
        attempts[key] += 1
        rows.append(replace(rating, attempt=attempts[key]))
    return FileResult(rows=rows, issues=issues, read=read, off_scale=dict(off_scale))


def summary_lines(spec: FileSpec, result: FileResult) -> list[str]:
    """Returns count-only summary lines for one file."""
    raters = {r.rater_id for r in result.rows if not r.is_reference}
    reference = sum(r.is_reference for r in result.rows)
    repeated = sum(1 for r in result.rows if r.attempt > 1)
    flags = Counter(r.flag or "none" for r in result.rows)
    unmatched = sum(1 for r in result.rows if r.flag == "reference" and not r.is_reference)
    line = (f"- {spec.level} {spec.year} ({spec.set_id}): read {result.read}, kept {len(result.rows)}, "
            f"raters {len(raters)}, reference rows {reference}, repeated ratings {repeated}, "
            f"flags {dict(sorted(flags.items()))}")
    lines = [line]
    if unmatched:
        lines.append(f"    reference-coloured rows whose id is not the reference id: {unmatched}")
    return lines + issue_lines(result)


def issue_lines(result: FileResult) -> list[str]:
    """Returns one count-only line per issue type, with tasks, reference rows and off-scale values."""
    lines = []
    for kind in sorted({i.issue for i in result.issues}):
        group = [i for i in result.issues if i.issue == kind]
        tasks = Counter("?" if i.task is None else str(i.task) for i in group)
        reference = sum(1 for i in group if i.is_reference == 1)
        line = (f"    issue {kind}: {len(group)} (reference rows {reference}; "
                f"by task {dict(sorted(tasks.items()))})")
        if values := result.off_scale.get(kind):
            line += "; values not on the scale: " + ", ".join(f"{v:g}" for v in sorted(values))
        lines.append(line)
    return lines


def reference_consistency(rows: list[Rating]) -> list[str]:
    """Compares the reference bands of each set across its years, by counts only.

    A set is rated in several years; its reference rating of an item should be the same
    in every year. An item disagrees if the years give it different bands; a year
    deviates on an item if its band differs from the most common band of that item.

    Args:
        rows: Harmonised rows.

    Returns:
        One line per set with reference rows in more than one year.
    """
    bands: dict[str, dict[tuple[int, int, str], dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r.is_reference and r.attempt == 1:
            bands[r.set_id][r.task, r.performance, r.criterion][r.year] = r.band
    lines = []
    for set_id, items in sorted(bands.items()):
        years = sorted({y for by_year in items.values() for y in by_year})
        if len(years) < 2:
            continue
        deviating = Counter(dict.fromkeys(years, 0))
        missing = Counter(dict.fromkeys(years, 0))
        disagree = 0
        for by_year in items.values():
            mode = Counter(by_year.values()).most_common(1)[0][0]
            disagree += len(set(by_year.values())) > 1
            for y in years:
                if y not in by_year:
                    missing[y] += 1
                elif by_year[y] != mode:
                    deviating[y] += 1
        lines.append(f"- {set_id}: years {', '.join(map(str, years))}; items {len(items)}; "
                     f"items where the years disagree {disagree}; "
                     f"items off the majority by year {dict(deviating)}; items missing by year {dict(missing)}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Harmonises every configured file; returns 1 if a file was skipped or a row had an issue."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML layout config")
    ap.add_argument("--root", type=Path, required=True, help="folder the config's file paths start from")
    ap.add_argument("--out", type=Path, default=Path("outputs/harmonised"))
    args = ap.parse_args(argv)
    layout = require(load_config(args.config).ratings, "[[files]] tables")
    all_rows: list[Rating] = []
    all_issues: list[Issue] = []
    lines: list[str] = []
    skipped = 0
    for spec in layout.files:
        try:
            result = harmonise_file(args.root, spec, layout)
        except (LayoutError, FileNotFoundError) as err:
            skipped += 1
            reason = "file not found" if isinstance(err, FileNotFoundError) else str(err)
            lines.append(f"- {spec.level} {spec.year} ({spec.set_id}): SKIPPED: {reason}")
            continue
        all_rows += result.rows
        all_issues += result.issues
        lines += summary_lines(spec, result)
    args.out.mkdir(parents=True, exist_ok=True)
    write_records(args.out / "ratings.csv", all_rows, OUTPUT_COLUMNS)
    write_records(args.out / "issues.csv", all_issues, ISSUE_COLUMNS)
    print(f"# Harmonised {len(all_rows)} ratings from {len(layout.files) - skipped} of "
          f"{len(layout.files)} files; {skipped} files skipped; {len(all_issues)} row issues")
    print("\n".join(lines))
    if consistency := reference_consistency(all_rows):
        print("\n# Reference ratings across years of the same set")
        print("\n".join(consistency))
    print(f"\nSaved to {args.out}/ratings.csv and {args.out}/issues.csv")
    return 1 if all_issues or skipped else 0


if __name__ == "__main__":
    sys.exit(main())
