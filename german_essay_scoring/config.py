"""Reads the private TOML config that describes the data layout.

The config stays outside version control (private/config.toml). Its parts, each optional:
- top level: data_root, the data folder on the server;
- top level: the rating workbooks, see `load_ratings` for the keys;
- [essays]: the essay PDFs, see `load_essays`;
- [tasks]: the task sheets, see `load_tasks`;
- [documents]: the reference documents, see `load_documents`.
"""

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FIELDS = ("rater_id", "criterion_code", "criterion_text", "points", "file_code", "country", "centre")
CRITERION_SOURCES = ("code", "text")
FILLS = ("all", "flags_only", "none")
DEFAULT_TEXT_TEMPLATE = "{level}_{task}.{performance}: {criterion}"

type Raw = dict[str, Any]  # a TOML table as tomllib returns it


class ConfigError(ValueError):
    """Signals a config that lacks a needed part or holds an unknown value."""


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
    criterion_source: str  # one of CRITERION_SOURCES
    columns: dict[str, str]
    quirks: tuple[str, ...]
    fills: str  # one of FILLS; used by tests/make_synthetic.py


@dataclass(frozen=True, kw_only=True)
class RatingLayout:
    """Holds the layout of the rating workbooks."""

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

    def scale_for(self, item: Item) -> Scale:
        """Returns the scale an item is rated on.

        Raises:
            KeyError: If no scale rule covers the item.
        """
        return self.scales[self.scale_of[(item.level, item.task, item.criterion)]]


@dataclass(frozen=True, kw_only=True)
class EssayTemplate:
    """Holds the file name and heading templates of synthetic essays of one level."""

    file: str
    heading: str


@dataclass(frozen=True, kw_only=True)
class EssayLayout:
    """Holds the essay file layout read from the [essays] table."""

    subdir: str
    file_pattern: re.Pattern[str]
    heading_pattern: re.Pattern[str]
    ignore_pattern: re.Pattern[str] | None  # PDFs that are not essays
    level_pattern: re.Pattern[str]
    synthetic: dict[str, EssayTemplate]  # level -> template


@dataclass(frozen=True, kw_only=True)
class TaskSheet:
    """Names one task sheet, its set and level, and optionally its text."""

    set_id: str
    path: str
    level: str
    text: str | None  # used instead of the file when that is only an image


@dataclass(frozen=True, kw_only=True)
class TaskSheetTemplate:
    """Holds the header, start line template and minutes of synthetic task sheets of one level."""

    header: str
    task_line: str
    minutes: tuple[int, ...]


@dataclass(frozen=True, kw_only=True)
class TaskLayout:
    """Holds the task-sheet layout read from the [tasks] table."""

    subdir: str
    task_start: re.Pattern[str]
    header_pattern: re.Pattern[str]
    sheets: tuple[TaskSheet, ...]
    synthetic: dict[str, TaskSheetTemplate]  # level -> template


@dataclass(frozen=True, kw_only=True)
class DocumentFile:
    """Names one configured document."""

    kind: str
    set_id: str
    path: str


@dataclass(frozen=True, kw_only=True)
class DocumentLayout:
    """Holds the reference documents read from the [documents] table."""

    subdir: str
    files: tuple[DocumentFile, ...]


@dataclass(frozen=True, kw_only=True)
class Config:
    """Holds every part of the config; a part the file lacks is None."""

    data_root: Path | None
    ratings: RatingLayout | None
    essays: EssayLayout | None
    tasks: TaskLayout | None
    documents: DocumentLayout | None


def require[T](part: T | None, name: str) -> T:
    """Returns a config part, or stops when the config lacks it.

    Args:
        part: The part, None if absent.
        name: How the config names the part, for the message.

    Returns:
        The part.

    Raises:
        ConfigError: If the part is None.
    """
    if part is None:
        raise ConfigError(f"the config has no {name}")
    return part


def load_config(path: Path) -> Config:
    """Reads every part of the config.

    Args:
        path: The TOML file.

    Returns:
        The parsed config.

    Raises:
        ConfigError: If a part names an unknown field, source, scale or fill, or a task
            sheet's set id does not give its level.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return Config(
        data_root=Path(raw["data_root"]) if "data_root" in raw else None,
        ratings=load_ratings(raw) if "files" in raw else None,
        essays=load_essays(raw["essays"]) if "essays" in raw else None,
        tasks=load_tasks(raw["tasks"]) if "tasks" in raw else None,
        documents=load_documents(raw["documents"]) if "documents" in raw else None,
    )


def load_ratings(raw: Raw) -> RatingLayout:
    """Reads the rating layout from the config's top level.

    Keys: reference_id, zero_tokens, missing_tokens, text_pattern (regex with groups
    task, performance, criterion), text_template, [flags] (fill ARGB -> flag name),
    [scales.NAME] (file_codes, points), [[code_blocks]] (level, first_code, tasks,
    performances, criteria; codes run task-major, then performance, then criterion),
    [[scale_rules]] (level, tasks, criteria, scale) and [[files]] (path, sheet, level,
    year, set_id, criterion_source, quirks, fills, [files.columns] field -> header).

    Args:
        raw: The whole config.

    Returns:
        The rating layout.

    Raises:
        ConfigError: If a file names an unknown field, source or fill, or a rule an unknown scale.
    """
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
        raise ConfigError(f"scale_rules name unknown scales: {sorted(unknown)}")
    return RatingLayout(
        reference_id=canonical_id(raw["reference_id"]),
        zero_tokens=frozenset(raw.get("zero_tokens", [])),
        missing_tokens=frozenset(raw.get("missing_tokens", [])),
        flags=dict(raw.get("flags", {})),
        scales=scales, scale_of=scale_of, code_items=code_items, criteria=criteria,
        text_pattern=re.compile(raw["text_pattern"]),
        text_template=raw.get("text_template", DEFAULT_TEXT_TEMPLATE),
        files=tuple(load_file_spec(f) for f in raw["files"]),
    )


def load_file_spec(raw: Raw) -> FileSpec:
    """Builds a FileSpec from one [[files]] table and checks its keys.

    Raises:
        ConfigError: If the table names an unknown column field, criterion source or fill.
    """
    columns = dict(raw["columns"])
    if unknown := set(columns) - set(FIELDS):
        raise ConfigError(f"{raw['path']}: unknown column fields {sorted(unknown)}")
    if raw["criterion_source"] not in CRITERION_SOURCES:
        raise ConfigError(f"{raw['path']}: criterion_source must be one of {CRITERION_SOURCES}")
    fills = raw.get("fills", "all")
    if fills not in FILLS:
        raise ConfigError(f"{raw['path']}: fills must be one of {FILLS}")
    return FileSpec(path=raw["path"], sheet=raw.get("sheet"), level=raw["level"], year=int(raw["year"]),
                    set_id=raw["set_id"], criterion_source=raw["criterion_source"], columns=columns,
                    quirks=tuple(raw.get("quirks", [])), fills=fills)


def canonical_id(value: object) -> str:
    """Returns an id as text: whole numbers without leading zeros or ".0", text stripped.

    Strips non-breaking spaces and zero-width characters too.
    """
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = re.sub("[​‌‍⁠﻿]", "", str(value).replace("\xa0", " ").strip())
    if re.fullmatch(r"\d+(\.0+)?", text):
        return str(int(text.split(".")[0]))
    return text


def load_essays(raw: Raw) -> EssayLayout:
    """Reads the [essays] table.

    Keys: subdir (folder under the data root holding one folder per set), file_pattern
    (regex on the file name with groups task and performance), heading_pattern (regex
    for header lines to drop), optional ignore_pattern (regex on the names of PDFs that
    are not essays), level_pattern (regex on the set folder name with group level), and
    [essays.synthetic.LEVEL] tables for tests/make_synthetic.py (file, heading:
    templates with {task} and {performance}; a heading may hold several lines).
    """
    return EssayLayout(
        subdir=raw["subdir"], file_pattern=re.compile(raw["file_pattern"]),
        heading_pattern=re.compile(raw["heading_pattern"]),
        ignore_pattern=re.compile(raw["ignore_pattern"]) if "ignore_pattern" in raw else None,
        level_pattern=re.compile(raw["level_pattern"]),
        synthetic={level: EssayTemplate(file=t["file"], heading=t["heading"])
                   for level, t in raw.get("synthetic", {}).items()},
    )


def load_tasks(raw: Raw) -> TaskLayout:
    """Reads the [tasks] table.

    Keys: subdir (folder under the data root holding one folder per set), task_start
    (regex for the line that starts a task, with group task, optional group minutes),
    header_pattern (regex for header and footer lines to drop), level_pattern (regex on
    the set id with group level), [[tasks.files]] (set_id, path, optional text used
    instead of the file) and [tasks.synthetic.LEVEL] tables for tests/make_synthetic.py
    (header, task_line with {task} and {minutes}, minutes: one per task).

    Raises:
        ConfigError: If level_pattern does not find the level of a sheet's set id.
    """
    level_pattern = re.compile(raw["level_pattern"])
    sheets = []
    for f in raw["files"]:
        level = level_pattern.search(f["set_id"])
        if level is None:
            raise ConfigError(f"[tasks] level_pattern finds no level in set_id {f['set_id']!r}")
        sheets.append(TaskSheet(set_id=f["set_id"], path=f["path"], level=level["level"], text=f.get("text")))
    return TaskLayout(
        subdir=raw["subdir"], task_start=re.compile(raw["task_start"]),
        header_pattern=re.compile(raw["header_pattern"]), sheets=tuple(sheets),
        synthetic={level: TaskSheetTemplate(header=t["header"], task_line=t["task_line"],
                                            minutes=tuple(t["minutes"]))
                   for level, t in raw.get("synthetic", {}).items()},
    )


def load_documents(raw: Raw) -> DocumentLayout:
    """Reads the [documents] table.

    Keys: subdir (folder under the data root holding one folder per set) and
    [[documents.files]] (kind, e.g. criteria; set_id; path inside the set folder).
    """
    return DocumentLayout(subdir=raw["subdir"],
                          files=tuple(DocumentFile(kind=f["kind"], set_id=f["set_id"], path=f["path"])
                                      for f in raw["files"]))
