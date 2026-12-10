"""Tests for german_essay_scoring.baseline on toy essays."""

import pytest

from german_essay_scoring import baseline
from german_essay_scoring.baseline import (
    ridge_prediction,
    score_level,
    sentence_count,
    solve,
    text_features,
    to_band,
)
from german_essay_scoring.score_essays import Case


def case(number: int, text: str, band: int | None) -> Case:
    """Returns one essay for task 1 with one criterion."""
    return Case(key=("L1_a", 1, number), level="L1", text=text, task_prompt="", rubric="", bands={"alpha": band})


def test_solve_finds_the_solution() -> None:
    """Solves 2x + y = 5, x + 3y = 10."""
    solution = solve([[2.0, 1.0], [1.0, 3.0]], [5.0, 10.0])

    assert solution == pytest.approx([1.0, 3.0])


def test_ridge_prediction_is_the_shrunken_slope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Halves the slope when the penalty equals the spread of the data."""
    monkeypatch.setattr(baseline, "RIDGE_PENALTY", 2.0)

    value = ridge_prediction([[-1.0], [1.0]], [1.0, 3.0], [1.0])

    assert value == pytest.approx(2.5)


def test_ridge_prediction_without_varying_features_is_the_mean() -> None:
    """Falls back to the mean instead of dividing by zero."""
    value = ridge_prediction([[5.0], [5.0]], [1.0, 2.0], [9.0])

    assert value == pytest.approx(1.5)


def test_text_features_of_a_small_text() -> None:
    """Gives two words a sentence, vocabulary range, long words and connectives as worked out by hand."""
    features = text_features("Ich komme. Weil Geburtstag!")

    assert features[1:] == pytest.approx([2.0, 22 / 4, 2.0, 0.25, 0.25])


def test_text_features_survive_a_text_without_words() -> None:
    """Gives finite numbers for a text of digits only."""
    features = text_features("123")

    assert features == [0.0] * 6


def test_capitals_and_umlauts_do_not_hide_connectives() -> None:
    """Recognises connectives spelled with a capital or sharp s."""
    features = text_features("Außerdem Während")

    assert features[-1] == 1.0


@pytest.mark.parametrize(("text", "expected"), [("Hallo! Wie geht es?", 2), ("Na ja...", 1), ("kein Punkt", 1)],
                         ids=["two", "dots", "unfinished"])
def test_sentence_count(text: str, expected: int) -> None:
    """Counts sentences with words in them."""
    count = sentence_count(text)

    assert count == expected


@pytest.mark.parametrize(("value", "expected"), [(-0.7, 0), (2.4, 2), (2.5, 3), (9.0, 4)],
                         ids=["below", "down", "half-up", "above"])
def test_to_band_rounds_onto_the_scale(value: float, expected: int) -> None:
    """Rounds to the nearest band and stays on the scale."""
    band = to_band(value)

    assert band == expected


def test_longer_essays_score_higher_when_length_pays() -> None:
    """Learns from the other essays that longer ones have higher bands."""
    cases = [case(n, "Wort " * 4 ** n, band) for n, band in enumerate([0, 0, 1, 3, 4, 4], start=1)]

    bands = [score.band for score in score_level(cases, "length only")]

    assert bands[0] < bands[-1]


def test_an_essays_own_reference_does_not_change_its_score() -> None:
    """Predicts the same band whatever the essay's own reference is."""
    others = [case(n, "Wort " * n, n) for n in range(1, 5)]

    bands = {score_level([case(0, "Wort Wort", own), *others], "text features")[0].band for own in (0, 4)}

    assert len(bands) == 1


def test_essay_with_disputed_reference_is_left_out() -> None:
    """Neither scores nor learns from an essay without an agreed reference."""
    scores = score_level([case(1, "a", 2), case(2, "b c", None), case(3, "d e f", 2)], "text features")

    assert [score.performance for score in scores] == [1, 3]
