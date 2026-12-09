"""Reads and writes the CSV tables the steps exchange, and reads spreadsheet cell fills."""

import csv
from collections.abc import Iterable, Sequence
from dataclasses import asdict, fields
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

type Row = dict[str, str]
type ItemKey = tuple[str, int, int]  # set_id, task, performance


def columns_of(record: "type[DataclassInstance]") -> list[str]:
    """Returns a record class's field names, in order, as table columns."""
    return [f.name for f in fields(record)]


def write_records(path: Path, records: Iterable["DataclassInstance"], columns: Sequence[str]) -> None:
    """Writes dataclass records as CSV with the given columns; None becomes an empty cell."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def read_rows(path: Path) -> list[Row]:
    """Returns the rows of a CSV table."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rated_items(path: Path) -> set[ItemKey]:
    """Returns the (set_id, task, performance) keys that have ratings in a harmonised ratings table."""
    return {(r["set_id"], int(r["task"]), int(r["performance"])) for r in read_rows(path)}


def fill_of(cell: object) -> str:
    """Returns a spreadsheet cell's solid fill colour as ARGB text, or "none"."""
    fill = getattr(cell, "fill", None)
    color = getattr(getattr(fill, "fgColor", None), "rgb", None)
    if not getattr(fill, "fill_type", None) or not isinstance(color, str):
        return "none"
    return color
