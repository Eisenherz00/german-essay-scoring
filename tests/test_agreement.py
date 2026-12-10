"""Tests for german_essay_scoring.agreement against values worked out by hand."""

from collections import Counter

import pytest

from german_essay_scoring.agreement import (
    Pairs,
    kappa_interval,
    mean_difference,
    mean_kappa,
    share_within,
    weighted_kappa,
)

PERFECT: Pairs = Counter({(0, 0): 2, (4, 4): 2})
MIXED: Pairs = Counter({(0, 0): 1, (1, 2): 1, (4, 2): 1})


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [(PERFECT, 1.0), (Counter({(0, 4): 1, (4, 0): 1}), -1.0), (Counter({(0, 0): 1, (0, 4): 1}), 0.0),
     # observed 0+1+4 = 5; by chance: 0->(0+4+4), 1->(1+1+1), 4->(16+4+4) = 35, over 3; 1 - 5*3/35
     (MIXED, 1 - 15 / 35)],
    ids=["perfect", "reversed", "constant-rating", "mixed"],
)
def test_weighted_kappa_matches_hand_calculation(pairs: Pairs, expected: float) -> None:
    """Gives 1 for perfect agreement, 0 for chance and the hand-calculated value in between."""
    kappa = weighted_kappa(pairs)

    assert kappa == pytest.approx(expected)


@pytest.mark.parametrize("pairs", [Counter(), Counter({(2, 2): 5})], ids=["no-pairs", "one-band-only"])
def test_weighted_kappa_is_none_where_undefined(pairs: Pairs) -> None:
    """Returns None instead of dividing by zero."""
    kappa = weighted_kappa(pairs)

    assert kappa is None


@pytest.mark.parametrize(("distance", "expected"), [(0, 1 / 3), (1, 2 / 3), (2, 1.0)])
def test_share_within_counts_near_misses(distance: int, expected: float) -> None:
    """Counts ratings up to the distance from the reference."""
    share = share_within(MIXED, distance)

    assert share == pytest.approx(expected)


def test_mean_difference_is_negative_for_a_strict_rater() -> None:
    """Subtracts the reference from the rating."""
    difference = mean_difference(Counter({(1, 2): 3, (2, 2): 1}))

    assert difference == -0.75


def test_kappa_interval_is_the_same_under_one_seed() -> None:
    """Draws the same samples for the same seed."""
    groups: list[Pairs] = [Counter({pair: 1}) for pair in ((0, 0), (1, 2), (4, 2), (3, 3))]

    intervals = {kappa_interval(groups, 1), kappa_interval(groups, 1)}

    assert len(intervals) == 1


def test_kappa_interval_holds_the_estimate() -> None:
    """Surrounds the kappa of the whole sample."""
    groups: list[Pairs] = [Counter({pair: 1}) for pair in ((0, 0), (1, 2), (4, 2), (3, 3), (2, 1), (0, 1))]
    kappa = weighted_kappa(sum(groups, Counter()))

    interval = kappa_interval(groups, 1)

    assert interval is not None and kappa is not None and interval[0] < kappa < interval[1]


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [([PERFECT, Counter({(0, 0): 1, (0, 4): 1})], 0.5), ([PERFECT, Counter()], None), ([], None)],
    ids=["two-criteria", "one-undefined", "none"],
)
def test_mean_kappa_averages_the_criteria(pairs: list[Pairs], expected: float | None) -> None:
    """Averages the kappas, or gives None where one is missing."""
    kappa = mean_kappa(pairs)

    assert kappa == expected


def test_mean_kappa_gives_no_credit_for_knowing_the_easier_criterion() -> None:
    """Is 0 for a rater who only knows that one criterion is rated higher, although the pooled kappa is not."""
    low: Pairs = Counter({(0, 0): 1, (0, 1): 1})
    high: Pairs = Counter({(4, 4): 1, (4, 3): 1})

    mean, pooled = mean_kappa([low, high]), weighted_kappa(low + high)

    assert mean == 0.0
    assert pooled == pytest.approx(1 - 8 / 104)
