"""Measures how well ratings agree with the reference, on ordinal bands."""

import random
from collections import Counter
from collections.abc import Sequence

BOOTSTRAP_SAMPLES = 1000

type Pairs = Counter[tuple[int, int]]  # (rating, reference) -> how often


def weighted_kappa(pairs: Pairs) -> float | None:
    """Returns the quadratic weighted kappa, None if it is undefined.

    It is undefined without pairs, or if ratings and references all have one and the same band.
    """
    total = pairs.total()
    ratings: Counter[int] = Counter()
    references: Counter[int] = Counter()
    for (rating, reference), n in pairs.items():
        ratings[rating] += n
        references[reference] += n
    observed = sum(n * (a - b) ** 2 for (a, b), n in pairs.items())
    by_chance = sum(m * n * (a - b) ** 2 for a, m in ratings.items() for b, n in references.items())
    return 1 - observed * total / by_chance if by_chance else None


def share_within(pairs: Pairs, distance: int) -> float:
    """Returns the share of ratings at most `distance` bands from the reference."""
    return sum(n for (a, b), n in pairs.items() if abs(a - b) <= distance) / pairs.total()


def mean_difference(pairs: Pairs) -> float:
    """Returns the mean of rating minus reference, in bands; negative means stricter."""
    return sum(n * (a - b) for (a, b), n in pairs.items()) / pairs.total()


def kappa_interval(groups: Sequence[Pairs], seed: int) -> tuple[float, float] | None:
    """Returns the 95 % bootstrap interval of the weighted kappa, resampling whole groups.

    Args:
        groups: The pairs of each essay, which are drawn together.
        seed: Seed of the resampling.

    Returns:
        The interval; None if kappa is undefined in every sample.
    """
    rng = random.Random(seed)
    kappas = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sample: Pairs = Counter()
        for group in rng.choices(groups, k=len(groups)):
            sample.update(group)
        if (kappa := weighted_kappa(sample)) is not None:
            kappas.append(kappa)
    if not kappas:
        return None
    kappas.sort()
    return kappas[int(0.025 * len(kappas))], kappas[min(int(0.975 * len(kappas)), len(kappas) - 1)]
