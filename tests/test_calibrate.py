"""Tests for german_essay_scoring.calibrate on toy essays."""

import csv
from collections.abc import Callable
from pathlib import Path

import pytest

from german_essay_scoring import calibrate
from german_essay_scoring.calibrate import hybrid, shifted
from german_essay_scoring.score_essays import Case
from german_essay_scoring.tables import ItemKey, read_rows

type Correction = Callable[[list[Case], str, dict[ItemKey, dict[str, int]]], list[tuple[Case, int]]]


def key(number: int) -> ItemKey:
    """Returns the key of one toy essay."""
    return ("L1_a", 1, number)


def case(number: int, reference: int | None) -> Case:
    """Returns one essay with one criterion."""
    return Case(key=key(number), level="L1", text="Wort", task_prompt="", rubric="", bands={"alpha": reference})


def bands_of(given: list[int]) -> dict[ItemKey, dict[str, int]]:
    """Returns the model's bands for essays 0, 1, ..."""
    return {key(n): {"alpha": band} for n, band in enumerate(given)}


def test_shift_lifts_a_strict_model() -> None:
    """Adds the one band by which the model is too strict."""
    found = shifted([case(n, reference) for n, reference in enumerate([2, 3, 4])], "alpha", bands_of([1, 2, 3]))

    assert [band for _, band in found] == [2, 3, 4]


def test_shift_stays_on_the_scale() -> None:
    """Does not lift the best band any further."""
    found = shifted([case(n, 4) for n in range(3)], "alpha", bands_of([4, 2, 2]))

    assert found[0][1] == 4


@pytest.mark.parametrize("method", [shifted, hybrid], ids=["shifted", "hybrid"])
@pytest.mark.parametrize("own", [0, 4], ids=["low", "high"])
def test_own_reference_does_not_change_the_correction(method: Correction, own: int) -> None:
    """Corrects an essay the same way whatever its own reference is."""
    others = [case(n, reference) for n, reference in enumerate([2, 3, 3, 2], start=1)]
    bands = bands_of([2, 1, 2, 3, 2])
    expected = method([case(0, 2), *others], "alpha", bands)[0][1]

    found = method([case(0, own), *others], "alpha", bands)

    assert found[0][1] == expected


@pytest.mark.parametrize("method", [shifted, hybrid], ids=["shifted", "hybrid"])
def test_essay_with_disputed_reference_is_left_out(method: Correction) -> None:
    """Skips an essay without an agreed reference."""
    found = method([case(0, 2), case(1, None), case(2, 3)], "alpha", bands_of([2, 2, 3]))

    assert [c.key for c, _ in found] == [key(0), key(2)]


def write_csv(path: Path, columns: str, rows: list[str]) -> None:
    """Writes a small CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([columns.split(","), *(row.split(",") for row in rows)])


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Writes the tables of three essays that the model rates one band too low; a fourth has no bands."""
    write_csv(tmp_path / "essays/essays.csv", "level,set_id,task,performance,text",
              [f"L1,L1_a,1,{n},Geheimtext" for n in range(4)])
    write_csv(tmp_path / "tasks/tasks.csv", "set_id,task,text", ["L1_a,1,x"])
    write_csv(tmp_path / "documents/documents.csv", "kind,set_id,text", ["criteria,L1_a,x"])
    write_csv(tmp_path / "harmonised/ratings.csv", "level,set_id,task,performance,criterion,attempt,is_reference,band",
              [f"L1,L1_a,1,{n},alpha,1,1,{n + 1}" for n in range(4)])
    write_csv(tmp_path / "scores/org--m/scores.csv", "context,set_id,task,performance,criterion,band",
              [*(f"examples,L1_a,1,{n},alpha,{n}" for n in range(3)), "rubric,L1_a,1,0,alpha,4"])
    return tmp_path


def run(folder: Path) -> int:
    """Corrects the toy model's bands."""
    return calibrate.main(["--tables", str(folder), "--scores", str(folder / "scores"), "--model", "org/m"])


def test_corrected_bands_are_written(folder: Path) -> None:
    """Writes the lifted bands of the chosen context."""
    run(folder)

    rows = read_rows(folder / "scores/org--m/calibrated.csv")

    assert [r["band"] for r in rows if r["context"] == "examples, shifted"] == ["1", "2", "3"]


def test_essay_without_bands_makes_the_run_return_one(folder: Path) -> None:
    """Returns 1 because the fourth essay was left out."""
    code = run(folder)

    assert code == 1


def test_summary_never_prints_the_essay(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Prints figures only."""
    run(folder)

    printed = capsys.readouterr().out

    assert ("mean kappa over the criteria" in printed, "Geheimtext" in printed) == (True, False)
