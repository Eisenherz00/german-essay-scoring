"""Tests for german_essay_scoring.build_data on a neutral toy layout."""

import contextlib
import io
from dataclasses import dataclass
from pathlib import Path

import make_synthetic
import pytest

from german_essay_scoring import build_data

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
performances = [1, 2]
criteria = ["alpha"]

[[scale_rules]]
level = "L1"
tasks = [1]
criteria = ["alpha"]
scale = "wide"

[[files]]
path = "ratings/a.xlsx"
level = "L1"
year = 2020
set_id = "L1_a"
criterion_source = "code"
[files.columns]
rater_id = "rater"
criterion_code = "crit"
file_code = "stored"

[essays]
subdir = "essays"
file_pattern = 'Task\\s*(?P<task>\\d+)_Example\\s*(?P<performance>\\d+)\\.pdf$'
heading_pattern = '^Task \\d+ Example \\d+$'
level_pattern = '^(?P<level>L\\d)_'

[essays.synthetic.L1]
file = "Task {task}_Example {performance}.pdf"
heading = "Task {task} Example {performance}"

[documents]
subdir = "docs"

[[documents.files]]
kind = "criteria"
set_id = "L1_a"
path = "criteria.pdf"
"""


@dataclass(frozen=True, kw_only=True)
class Built:
    """Holds the exit code, output folder and print-out of one build."""

    code: int
    out: Path
    printed: str


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """Builds everything from synthetic data."""
    base = tmp_path_factory.mktemp("toy")
    config = base / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        make_synthetic.main(["--config", str(config), "--out", str(base / "synthetic")])
        code = build_data.main(["--config", str(config), "--root", str(base / "synthetic"), "--model", "any",
                                "--out", str(base / "out")], lambda name: lambda prompt: '{"header_lines": [1]}')
    return Built(code=code, out=base / "out", printed=printed.getvalue())


@pytest.mark.parametrize(
    "table",
    ["harmonised/ratings.csv", "harmonised/issues.csv", "essays/essays.csv", "documents/documents.csv"],
)
def test_every_configured_table_is_built(built: Built, table: str) -> None:
    """Writes each table of a configured step into its own folder."""
    path = built.out / table

    assert path.is_file()


def test_unconfigured_step_is_skipped(built: Built) -> None:
    """Skips the task step, whose table is absent from the config, and writes no task folder."""
    printed = built.printed

    assert ("## tasks\nskipped: not in the config" in printed, (built.out / "tasks").exists()) == (True, False)


def test_build_without_problems_returns_zero(built: Built) -> None:
    """Returns 0 when every configured step ran without a problem."""
    code = built.code

    assert code == 0


def test_without_any_data_folder_it_stops(tmp_path: Path) -> None:
    """Stops with a message when neither --root nor data_root is given."""
    config = tmp_path / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")

    with pytest.raises(SystemExit, match="data_root"):
        build_data.main(["--config", str(config), "--model", "any", "--out", str(tmp_path / "out")])
