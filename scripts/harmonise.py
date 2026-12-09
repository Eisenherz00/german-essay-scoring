"""Harmonises rating workbooks of several layouts into one long table (run on the server).

Every layout detail (files, sheets, column names, criterion codes, scales, fill
colours, odd tokens) comes from a TOML config kept outside the repository; see
`load_config` for its keys. Each output row is one rating: rater x item x criterion.

Outputs, written to --out:
- ratings.csv with OUTPUT_COLUMNS;
- issues.csv with file, sheet row, column and issue type of every row that could
  not be read; it never holds cell values.
The printed summary holds counts only, so it is safe to share.

Usage:
    python scripts/harmonise.py --config private/config.toml --root <data_dir> --out outputs/harmonised
"""

import argparse
import csv
import re
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

OUTPUT_COLUMNS = [
    "level", "year", "set_id", "task", "performance", "criterion", "rater_id", "attempt",
    "is_reference", "band", "points", "scale", "flag", "country", "centre", "source_file", "source_row",
]
FIELDS = ("rater_id", "criterion_code", "criterion_text", "points", "file_code", "country", "centre")
TOLERANCE = 1e-9
MAX_SHOWN_HEADER = 40
INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
ISSUE_COLUMNS = ["source_file", "source_row", "column", "issue", "task", "is_reference"]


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
class Scale:
    """Holds one rating scale: the stored codes and the points of its ordered bands."""

    name: str
    file_codes: tuple[float, ...]
    points: tuple[float, ...]


@dataclass(frozen=True, kw_only=True)
class Item:
    """Identifies one rated unit: level, task, performance and criterion."""

    level: str
    task: int
    performance: int
    criterion: str


@dataclass(frozen=True, kw_only=True)
class FileSpec:
    """Describes one workbook: where it is, which sheet, what it holds and its column names."""

    path: str
    sheet: str | None
    level: str
    year: int
    set_id: str
    criterion_source: str  # "code" or "text"
    columns: dict[str, str]
    quirks: tuple[str, ...]
    fills: str  # "all", "flags_only" or "none"; used by make_synthetic.py


@dataclass(frozen=True, kw_only=True)
class Config:
    """Holds the whole data layout read from the TOML config."""

    reference_id: str
    zero_tokens: frozenset[str]
    missing_tokens: frozenset[str]
    flags: dict[str, str]
    scales: dict[str, Scale]
    scale_of: dict[tuple[str, int, str], str]
    code_items: dict[int, Item]
    criteria: dict[str, tuple[str, ...]]
    text_pattern: re.Pattern[str]
    text_template: str
    files: tuple[FileSpec, ...]


def load_config(path: Path) -> Config:
    """Reads the layout config.

    Keys: reference_id, zero_tokens, missing_tokens, text_pattern (regex with groups
    task, performance, criterion), text_template, [flags] (fill ARGB -> flag name),
    [scales.NAME] (file_codes, points), [[code_blocks]] (level, first_code, tasks,
    performances, criteria; codes run task-major, then performance, then criterion),
    [[scale_rules]] (level, tasks, criteria, scale) and [[files]] (path, sheet, level,
    year, set_id, criterion_source, quirks, fills, [files.columns] field -> header).

    Args:
        path: The TOML file.

    Returns:
        The parsed config.

    Raises:
        ValueError: If a file names an unknown field, source or scale.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    scales = {name: Scale(name=name, file_codes=tuple(map(float, s["file_codes"])),
                          points=tuple(map(float, s["points"])))
              for name, s in raw["scales"].items()}
    code_items: dict[int, Item] = {}
    criteria: dict[str, tuple[str, ...]] = {}
    for block in raw["code_blocks"]:
        criteria[block["level"]] = tuple(block["criteria"])
        code = block["first_code"]
        for task in block["tasks"]:
            for performance in block["performances"]:
                for criterion in block["criteria"]:
                    code_items[code] = Item(level=block["level"], task=task,
                                            performance=performance, criterion=criterion)
                    code += 1
    scale_of = {(rule["level"], task, criterion): rule["scale"]
                for rule in raw["scale_rules"] for task in rule["tasks"] for criterion in rule["criteria"]}
    if unknown := set(scale_of.values()) - set(scales):
        raise ValueError(f"scale_rules name unknown scales: {sorted(unknown)}")
    files = tuple(parse_file_spec(f) for f in raw["files"])
    return Config(
        reference_id=parse_id(raw["reference_id"]),
        zero_tokens=frozenset(raw.get("zero_tokens", [])),
        missing_tokens=frozenset(raw.get("missing_tokens", [])),
        flags=dict(raw.get("flags", {})),
        scales=scales, scale_of=scale_of, code_items=code_items, criteria=criteria,
        text_pattern=re.compile(raw["text_pattern"]),
        text_template=raw.get("text_template", "{level}_{task}.{performance}: {criterion}"),
        files=files,
    )


def parse_file_spec(raw: dict) -> FileSpec:
    """Builds a FileSpec from one [[files]] table and checks its keys."""
    columns = dict(raw["columns"])
    if unknown := set(columns) - set(FIELDS):
        raise ValueError(f"{raw['path']}: unknown column fields {sorted(unknown)}")
    if raw["criterion_source"] not in ("code", "text"):
        raise ValueError(f"{raw['path']}: criterion_source must be 'code' or 'text'")
    return FileSpec(path=raw["path"], sheet=raw.get("sheet"), level=raw["level"], year=int(raw["year"]),
                    set_id=raw["set_id"], criterion_source=raw["criterion_source"], columns=columns,
                    quirks=tuple(raw.get("quirks", [])), fills=raw.get("fills", "all"))


# --- cell parsing -------------------------------------------------------------

def clean_text(value: object) -> str:
    """Returns a cell as text with non-breaking spaces turned into spaces and edges stripped."""
    return str(value).replace("\xa0", " ").strip()


def parse_id(value: object) -> str:
    """Returns an id as canonical text: whole numbers without leading zeros or ".0", text stripped."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = INVISIBLE.sub("", clean_text(value))
    if re.fullmatch(r"\d+(\.0+)?", text):
        return str(int(text.split(".")[0]))
    return text


def parse_optional_id(value: object, config: Config) -> str:
    """Returns an optional id as canonical text, or "" when empty or a missing token."""
    if value is None or clean_text(value) in config.missing_tokens:
        return ""
    return parse_id(value)


def parse_number(value: object, config: Config, column: str) -> float | None:
    """Parses a numeric cell, mapping zero tokens to 0 and missing tokens to None.

    Raises:
        RowIssue: If the cell is neither a number nor a known token.
    """
    if value is None:
        return None
    text = clean_text(value)
    if text == "" or text in config.missing_tokens:
        return None
    if text in config.zero_tokens:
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

def resolve_item(cells: dict[str, object], spec: FileSpec, config: Config) -> Item:
    """Finds the item a row rates, from the criterion code or the criterion text.

    Raises:
        RowIssue: If the code or text is missing, unknown or of another level.
    """
    if spec.criterion_source == "code":
        code = parse_number(cells.get("criterion_code"), config, spec.columns["criterion_code"])
        item = config.code_items.get(int(code)) if code is not None else None
        if item is None or item.level != spec.level:
            raise RowIssue("unknown_criterion_code", spec.columns["criterion_code"])
        return item
    text = clean_text(cells.get("criterion_text") or "")
    match = config.text_pattern.match(text)
    if not match or match["criterion"] not in config.criteria.get(spec.level, ()):
        raise RowIssue("unknown_criterion_text", spec.columns["criterion_text"])
    return Item(level=spec.level, task=int(match["task"]), performance=int(match["performance"]),
                criterion=match["criterion"])


def resolve_band(cells: dict[str, object], spec: FileSpec, scale: Scale, config: Config) -> int:
    """Returns the band from the points column, else from the stored code; checks they agree.

    Raises:
        RowIssue: If no score is present, a value is off the scale, or points and code disagree.
    """
    band_points = band_code = None
    if "points" in spec.columns:
        points = parse_number(cells.get("points"), config, spec.columns["points"])
        if points is not None:
            band_points = band_of(points, scale.points, "points_off_scale", spec.columns["points"])
    if "file_code" in spec.columns:
        code = parse_number(cells.get("file_code"), config, spec.columns["file_code"])
        if code is not None:
            band_code = band_of(code, scale.file_codes, "code_off_scale", spec.columns["file_code"])
    if band_points is not None and band_code is not None and band_points != band_code:
        raise RowIssue("points_code_mismatch", spec.columns["points"])
    band = band_points if band_points is not None else band_code
    if band is None:
        raise RowIssue("missing_score", spec.columns.get("points", spec.columns.get("file_code", "")))
    return band


def harmonise_row(cells: dict[str, object], fill: str, spec: FileSpec, config: Config) -> dict[str, object]:
    """Turns one sheet row into an output row (without attempt and source fields).

    Raises:
        RowIssue: If any part of the row cannot be read.
    """
    if cells.get("rater_id") is None or clean_text(cells["rater_id"]) == "":
        raise RowIssue("missing_rater_id", spec.columns["rater_id"])
    item = resolve_item(cells, spec, config)
    scale_name = config.scale_of.get((item.level, item.task, item.criterion))
    if scale_name is None:
        raise RowIssue("no_scale_for_item")
    scale = config.scales[scale_name]
    band = resolve_band(cells, spec, scale, config)
    if fill != "none" and fill not in config.flags:
        raise RowIssue("unknown_fill")
    rater_id = parse_id(cells["rater_id"])
    return {
        "level": item.level, "year": spec.year, "set_id": spec.set_id, "task": item.task,
        "performance": item.performance, "criterion": item.criterion, "rater_id": rater_id,
        "is_reference": int(rater_id == config.reference_id), "band": band,
        "points": scale.points[band], "scale": scale.name, "flag": config.flags.get(fill, ""),
        "country": parse_optional_id(cells.get("country"), config),
        "centre": parse_optional_id(cells.get("centre"), config),
    }


# --- workbook reading -------------------------------------------------------------

def fill_of(cell: object) -> str:
    """Returns a cell's solid fill colour as ARGB text, or "none"."""
    fill = getattr(cell, "fill", None)
    color = getattr(getattr(fill, "fgColor", None), "rgb", None)
    if not getattr(fill, "fill_type", None) or not isinstance(color, str):
        return "none"
    return color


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
            cells = {f: row[i].value if i < len(row) else None for f, i in position.items()}
            yield number, cells, fill_of(row[0]) if row else "none"
    finally:
        wb.close()


@dataclass(frozen=True, kw_only=True)
class FileResult:
    """Holds the harmonised rows and the issues of one file."""

    rows: list[dict[str, object]]
    issues: list[dict[str, object]]
    read: int
    off_scale: dict[str, set[float]]  # issue type -> score values not on the scale; printed, never saved


def issue_record(cells: dict[str, object], spec: FileSpec, config: Config, number: int,
                 issue: RowIssue) -> dict[str, object]:
    """Describes a failed row by position, issue type, task and reference marker, never by value."""
    try:
        task: object = resolve_item(cells, spec, config).task
    except RowIssue:
        task = ""
    rater = cells.get("rater_id")
    is_reference = "" if rater is None else int(parse_id(rater) == config.reference_id)
    return {"source_file": spec.path, "source_row": number, "column": issue.column,
            "issue": issue.kind, "task": task, "is_reference": is_reference}


def harmonise_file(root: Path, spec: FileSpec, config: Config) -> FileResult:
    """Harmonises one workbook, numbering repeated ratings of the same rater and item as attempts."""
    rows, issues, read = [], [], 0
    off_scale: dict[str, set[float]] = defaultdict(set)
    attempts: Counter[tuple[str, int, int, str]] = Counter()
    for number, cells, fill in iter_rows(root / spec.path, spec):
        read += 1
        try:
            out = harmonise_row(cells, fill, spec, config)
        except RowIssue as issue:
            issues.append(issue_record(cells, spec, config, number, issue))
            if issue.score is not None:
                off_scale[issue.kind].add(issue.score)
            continue
        key = (str(out["rater_id"]), int(out["task"]), int(out["performance"]), str(out["criterion"]))
        attempts[key] += 1
        rows.append(out | {"attempt": attempts[key], "source_file": spec.path, "source_row": number})
    return FileResult(rows=rows, issues=issues, read=read, off_scale=dict(off_scale))


def summary_lines(spec: FileSpec, result: FileResult) -> list[str]:
    """Returns count-only summary lines for one file."""
    raters = {r["rater_id"] for r in result.rows if not r["is_reference"]}
    reference = sum(int(r["is_reference"]) for r in result.rows)
    repeated = sum(1 for r in result.rows if int(r["attempt"]) > 1)
    flags = Counter(str(r["flag"]) or "none" for r in result.rows)
    unmatched = sum(1 for r in result.rows if r["flag"] == "reference" and not r["is_reference"])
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
    for kind in sorted({str(i["issue"]) for i in result.issues}):
        group = [i for i in result.issues if i["issue"] == kind]
        tasks = Counter(str(i["task"]) or "?" for i in group)
        reference = sum(1 for i in group if i["is_reference"] == 1)
        line = (f"    issue {kind}: {len(group)} (reference rows {reference}; "
                f"by task {dict(sorted(tasks.items()))})")
        if values := result.off_scale.get(kind):
            line += "; values not on the scale: " + ", ".join(f"{v:g}" for v in sorted(values))
        lines.append(line)
    return lines


def reference_consistency(rows: list[dict[str, object]]) -> list[str]:
    """Compares the reference bands of each set across its years, by counts only.

    A set is rated in several years; its reference rating of an item should be the same
    in every year. An item disagrees if the years give it different bands; a year
    deviates on an item if its band differs from the most common band of that item.

    Args:
        rows: Harmonised rows.

    Returns:
        One line per set with reference rows in more than one year.
    """
    bands: dict[str, dict[tuple[object, ...], dict[int, int]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if r["is_reference"] and int(r["attempt"]) == 1:
            item = (r["task"], r["performance"], r["criterion"])
            bands[str(r["set_id"])][item][int(r["year"])] = int(r["band"])
    lines = []
    for set_id, items in sorted(bands.items()):
        years = sorted({y for by_year in items.values() for y in by_year})
        if len(years) < 2:
            continue
        deviating = Counter({y: 0 for y in years})
        missing = Counter({y: 0 for y in years})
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


def write_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    """Writes rows as CSV with the given columns."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Harmonises every configured file; returns 1 if a file was skipped or a row had an issue."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML layout config")
    ap.add_argument("--root", type=Path, required=True, help="folder the config's file paths start from")
    ap.add_argument("--out", type=Path, default=Path("outputs/harmonised"))
    args = ap.parse_args(argv)
    config = load_config(args.config)
    all_rows, all_issues, lines, skipped = [], [], [], 0
    for spec in config.files:
        try:
            result = harmonise_file(args.root, spec, config)
        except (LayoutError, FileNotFoundError) as err:
            skipped += 1
            reason = "file not found" if isinstance(err, FileNotFoundError) else str(err)
            lines.append(f"- {spec.level} {spec.year} ({spec.set_id}): SKIPPED: {reason}")
            continue
        all_rows += result.rows
        all_issues += result.issues
        lines += summary_lines(spec, result)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "ratings.csv", all_rows, OUTPUT_COLUMNS)
    write_csv(args.out / "issues.csv", all_issues, ISSUE_COLUMNS)
    print(f"# Harmonised {len(all_rows)} ratings from {len(config.files) - skipped} of "
          f"{len(config.files)} files; {skipped} files skipped; {len(all_issues)} row issues")
    print("\n".join(lines))
    if consistency := reference_consistency(all_rows):
        print("\n# Reference ratings across years of the same set")
        print("\n".join(consistency))
    print(f"\nSaved to {args.out}/ratings.csv and {args.out}/issues.csv")
    return 1 if all_issues or skipped else 0


if __name__ == "__main__":
    sys.exit(main())
