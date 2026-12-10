"""Tests for german_essay_scoring.analyse on toy ratings."""

import csv
import random
from pathlib import Path

import pytest

from german_essay_scoring import analyse
from german_essay_scoring.analyse import (
    Figures,
    complete,
    figures_of,
    item_errors,
    pairs_by_criterion,
    read_raters,
    share_below,
    simulate,
    size_lines,
)
from german_essay_scoring.calibrate import Bands
from german_essay_scoring.tables import ItemKey, read_rows

WEAK: ItemKey = ("L1_a", 1, 1)
STRONG: ItemKey = ("L1_a", 1, 2)
TRUTH: Bands = {WEAK: {"alpha": 1}, STRONG: {"alpha": 3}}
STRICT: Bands = {WEAK: {"alpha": 0}, STRONG: {"alpha": 2}}


def test_figures_of_a_strict_rater() -> None:
    """Gives no exact agreement and one band too strict; kappa is 1 - 2*2/(1+9+1+1) as worked out by hand."""
    figures = figures_of(STRICT, TRUTH)

    assert figures == Figures(kappa=1 - 4 / 12, exact=0.0, difference=-1.0)


def test_pairs_leave_out_items_only_one_side_holds() -> None:
    """Pairs the one item both rated."""
    pairs = pairs_by_criterion({WEAK: {"alpha": 2, "beta": 4}}, TRUTH)

    assert pairs == {"alpha": {(2, 1): 1}}


def test_rater_with_a_missing_item_is_not_complete() -> None:
    """Keeps only the rater who rated both essays."""
    raters = complete([STRICT, {WEAK: {"alpha": 1}}], TRUTH)

    assert raters == [STRICT]


def test_simulated_raters_come_from_the_pool() -> None:
    """Gives the figures of the pool's raters, who agree fully with each other."""
    figures, kappas = simulate([[STRICT, STRICT]], TRUTH, random.Random(1))

    assert (set(figures), set(kappas)) == ({figures_of(STRICT, TRUTH)}, {1.0})


def test_simulation_is_the_same_under_one_seed() -> None:
    """Draws the same raters for the same seed."""
    pools = [[STRICT, TRUTH, {WEAK: {"alpha": 4}, STRONG: {"alpha": 0}}]]

    first, second = simulate(pools, TRUTH, random.Random(1)), simulate(pools, TRUTH, random.Random(1))

    assert first == second


@pytest.mark.parametrize(("value", "expected"), [(0.0, 0.0), (2.0, 0.5), (9.0, 1.0)], ids=["lowest", "tie", "highest"])
def test_share_below_counts_ties_as_half(value: float, expected: float) -> None:
    """Places a value among others."""
    share = share_below([1.0, 2.0, 3.0], value)

    assert share == expected


def test_errors_start_with_the_worst_essay() -> None:
    """Lists the essay that is two bands off first, with the share of raters who agree with the model."""
    errors = item_errors(TRUTH, {WEAK: {"alpha": 1}, STRONG: {"alpha": 1}}, {"L1_a": [STRICT, {STRONG: {"alpha": 1}}]})

    assert [(e.performance, e.model, e.reference, e.bands_off, e.raters_giving_the_models_band) for e in errors] == [
        (2, "D", "B", -2, 0.5), (1, "D", "D", 0, 0.0)]


def test_more_essays_narrow_the_interval() -> None:
    """Makes the interval narrower from 25 to 400 essays."""
    truth = {("s", 1, n): {"alpha": n % 5} for n in range(30)}
    model = {key: {"alpha": min(4, bands["alpha"] + key[2] % 3)} for key, bands in truth.items()}

    widths = [float(line.split("+/- ")[1]) for line in size_lines(truth, model)]

    assert widths[-1] < widths[1]


RATING_COLUMNS = "level,year,set_id,task,performance,criterion,rater_id,attempt,is_reference,band"


def write_csv(path: Path, columns: str, rows: list[str]) -> None:
    """Writes a small CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([columns.split(","), *(row.split(",") for row in rows)])


def test_raters_are_kept_apart_by_year_and_second_attempts_left_out(tmp_path: Path) -> None:
    """Counts the same id in two years as two raters."""
    write_csv(tmp_path / "r.csv", RATING_COLUMNS,
              ["L1,2020,L1_a,1,1,alpha,7,1,0,2", "L1,2020,L1_a,1,1,alpha,7,2,0,4", "L1,2021,L1_a,1,1,alpha,7,1,0,3",
               "L1,2020,L1_a,1,1,alpha,0,1,1,1"])

    raters = read_raters(tmp_path / "r.csv")

    assert raters == {"L1_a": [{WEAK: {"alpha": 2}}, {WEAK: {"alpha": 3}}]}


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """Writes the tables of two essays, three raters and one model."""
    write_csv(tmp_path / "essays/essays.csv", "level,set_id,task,performance,text",
              [f"L1,L1_a,1,{n},Geheimtext" for n in (1, 2)])
    write_csv(tmp_path / "tasks/tasks.csv", "set_id,task,text", ["L1_a,1,x"])
    write_csv(tmp_path / "documents/documents.csv", "kind,set_id,text", ["criteria,L1_a,x"])
    write_csv(tmp_path / "harmonised/ratings.csv", RATING_COLUMNS,
              [*(f"L1,2020,L1_a,1,{n},alpha,0,1,1,{2 * n - 1}" for n in (1, 2)),
               *(f"L1,2020,L1_a,1,{n},alpha,9{r},1,0,{n + r}" for n in (1, 2) for r in range(3))])
    write_csv(tmp_path / "scores/org--m/scores.csv", "context,set_id,task,performance,criterion,band",
              [f"examples,L1_a,1,{n},alpha,{n}" for n in (1, 2)])
    return tmp_path


def run(folder: Path, context: str = "examples") -> int:
    """Analyses the toy model."""
    return analyse.main(["--tables", str(folder), "--scores", str(folder / "scores"), "--model", "org/m",
                         "--context", context])


def test_summary_places_the_model_without_showing_text_or_rater_ids(
        folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Prints the model's place among three raters, and neither essays nor ids of raters."""
    run(folder)

    printed = capsys.readouterr().out

    assert ("from 3 complete raters of 1 sets" in printed, "Geheimtext" in printed, " 90" in printed) == (
        True, False, False)


def test_error_list_is_written(folder: Path) -> None:
    """Writes one row per item, the worse essay first."""
    run(folder)

    rows = read_rows(folder / "scores/org--m/errors.csv")

    assert [(r["performance"], r["bands_off"]) for r in rows] == [("2", "-1"), ("1", "0")]


def test_unknown_context_stops_the_run(folder: Path) -> None:
    """Refuses a context the model was not run in."""
    with pytest.raises(SystemExit):
        run(folder, "nonsense")
