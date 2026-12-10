"""Analyses a model's scores: against single human raters, essay by essay, and by sample size.

- Raters: a simulated rater is one real rater drawn at random for each set of a level. The
  model and 1,000 simulated raters are compared with the reference on the same essays, which
  shows where the model would stand among the raters. Two simulated raters are also
  compared with each other.
- Errors: the essays on which the model is furthest from the reference.
- Sample size: how wide the interval of the mean kappa would be with more essays like these.

errors.csv, written next to the model's scores.csv, lists every item with the model's and the
reference band, and stays on the server. The printed summary holds counts, essay ids and
agreement figures only, so it is safe to share.

Usage:
    make analyse
"""

import argparse
import random
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from german_essay_scoring.agreement import (
    Pairs,
    mean_difference,
    mean_kappa,
    mean_kappa_interval,
    share_within,
)
from german_essay_scoring.calibrate import Bands, read_bands
from german_essay_scoring.score_essays import (
    BANDS,
    SEED,
    Case,
    essay_key,
    kappa_text,
    read_cases,
    read_humans,
    scores_folder,
)
from german_essay_scoring.tables import ItemKey, columns_of, iter_rows, write_records

DRAWS = 1000
SAMPLE_SIZES = (25, 50, 100, 200, 400)
LISTED_ESSAYS = 10


@dataclass(frozen=True, kw_only=True)
class Figures:
    """Holds how well one rater agrees with the reference."""

    kappa: float  # mean over the criteria
    exact: float
    difference: float


@dataclass(frozen=True, kw_only=True)
class ItemError:
    """Holds one item of the error list; its fields are the columns of errors.csv."""

    set_id: str
    task: int
    performance: int
    essay_bands_off: float  # mean over the essay's criteria
    criterion: str
    model: str
    reference: str
    bands_off: int  # model minus reference
    raters_giving_the_models_band: float  # share


def pairs_by_criterion(given: Bands, truth: Bands) -> dict[str, Pairs]:
    """Pairs two sets of bands, over the items both hold."""
    pairs: dict[str, Pairs] = defaultdict(Counter)
    for key, bands in truth.items():
        for criterion, band in bands.items():
            if (own := given.get(key, {}).get(criterion)) is not None:
                pairs[criterion][own, band] += 1
    return dict(pairs)


def figures_of(given: Bands, truth: Bands) -> Figures | None:
    """Returns how well the bands agree with the reference, None if kappa is undefined."""
    pairs = pairs_by_criterion(given, truth)
    kappa = mean_kappa(pairs.values())
    if kappa is None:
        return None
    pooled: Pairs = sum(pairs.values(), Counter())
    return Figures(kappa=kappa, exact=share_within(pooled, 0), difference=mean_difference(pooled))


def read_raters(path: Path) -> dict[str, list[Bands]]:
    """Reads the first attempt of every human rater, by set; a rater counts anew in each year."""
    raters: dict[tuple[str, str, str], Bands] = defaultdict(lambda: defaultdict(dict))
    for row in iter_rows(path):
        if row["is_reference"] != "1" and row["attempt"] == "1":
            rater = raters[row["set_id"], row["year"], row["rater_id"]]
            rater[essay_key(row)][row["criterion"]] = int(row["band"])
    by_set: dict[str, list[Bands]] = defaultdict(list)
    for (set_id, _, _), bands in raters.items():
        by_set[set_id].append(dict(bands))
    return dict(by_set)


def complete(raters: Iterable[Bands], truth: Bands) -> list[Bands]:
    """Returns the raters of one set who rated every item of its reference."""
    return [rater for rater in raters
            if all(criterion in rater.get(key, {}) for key, bands in truth.items() for criterion in bands)]


def simulate(pools: Sequence[list[Bands]], truth: Bands, rng: random.Random) -> tuple[list[Figures], list[float]]:
    """Draws simulated raters, and pairs of them.

    Args:
        pools: The complete raters of each set.
        truth: The reference bands.
        rng: The random generator.

    Returns:
        The figures of each simulated rater against the reference, and the mean kappa of
        each pair of simulated raters with each other.
    """
    figures: list[Figures] = []
    kappas: list[float] = []
    for _ in range(DRAWS):
        drawn = [rng.sample(pool, 2) for pool in pools]
        first = {key: bands for pair in drawn for key, bands in pair[0].items() if key in truth}
        second = {key: bands for pair in drawn for key, bands in pair[1].items() if key in truth}
        if found := figures_of(first, truth):
            figures.append(found)
        if (kappa := mean_kappa(pairs_by_criterion(first, second).values())) is not None:
            kappas.append(kappa)
    return figures, kappas


def spread(values: Iterable[float]) -> tuple[float, float, float]:
    """Returns the median and the bounds of the middle 95 %."""
    ordered = sorted(values)
    return (statistics.median(ordered), ordered[int(0.025 * len(ordered))],
            ordered[min(int(0.975 * len(ordered)), len(ordered) - 1)])


def share_below(values: Sequence[float], value: float) -> float:
    """Returns the share of values below a value, counting ties as half."""
    return sum(0.5 if v == value else float(v < value) for v in values) / len(values)


def rater_lines(level: str, truth: Bands, raters: dict[str, list[Bands]], models: dict[str, Bands],
                rng: random.Random) -> list[str]:
    """Returns where the model stands among the human raters of one level.

    Args:
        level: The level.
        truth: The reference bands of the level's essays.
        raters: The human raters of each set.
        models: The model's bands in each context.
        rng: The random generator.
    """
    sets = sorted({key[0] for key in truth})
    pools = [complete(raters.get(s, []), {k: b for k, b in truth.items() if k[0] == s}) for s in sets]
    if any(len(pool) < 2 for pool in pools):
        return [f"- {level}: a set has fewer than two complete raters"]
    figures, kappas = simulate(pools, truth, rng)
    if not figures or not kappas:
        return [f"- {level}: kappa undefined for every simulated rater"]
    kappa, low, high = spread(f.kappa for f in figures)
    exact, difference = spread(f.exact for f in figures), spread(f.difference for f in figures)
    lines = [
        f"- {level}: {DRAWS} simulated raters, from {sum(map(len, pools))} complete raters of {len(sets)} sets",
        (f"    human rater: mean kappa {kappa:.2f} [{low:.2f}, {high:.2f}]; "
        f"exact {exact[0]:.0%} [{exact[1]:.0%}, {exact[2]:.0%}]; "
        f"mean difference {difference[0]:+.2f} [{difference[1]:+.2f}, {difference[2]:+.2f}]"),
        "    two human raters with each other: mean kappa {:.2f} [{:.2f}, {:.2f}]".format(*spread(kappas)),
    ]
    for context, bands in models.items():
        own = figures_of(bands, truth)
        if own is None:
            lines.append(f"    model, {context}: kappa undefined")
            continue
        better = share_below([f.kappa for f in figures], own.kappa)
        more_exact = share_below([f.exact for f in figures], own.exact)
        stricter = share_below([-f.difference for f in figures], -own.difference)
        lines.append(f"    model, {context}: mean kappa {own.kappa:.2f}, above {better:.0%} of raters; "
                     f"exact {own.exact:.0%}, above {more_exact:.0%}; "
                     f"mean difference {own.difference:+.2f}, stricter than {stricter:.0%}")
    return lines


def item_errors(truth: Bands, model: Bands, raters: dict[str, list[Bands]]) -> list[ItemError]:
    """Lists every item with the model's error, the essays furthest from the reference first."""
    errors = []
    for key, bands in truth.items():
        given = model.get(key, {})
        off = {criterion: given[criterion] - band for criterion, band in bands.items() if criterion in given}
        for criterion, distance in off.items():
            human = [r[key][criterion] for r in raters.get(key[0], []) if criterion in r.get(key, {})]
            errors.append(ItemError(
                set_id=key[0], task=key[1], performance=key[2],
                essay_bands_off=statistics.fmean(map(abs, off.values())),
                criterion=criterion, model=BANDS[given[criterion]], reference=BANDS[bands[criterion]],
                bands_off=distance,
                raters_giving_the_models_band=human.count(given[criterion]) / len(human) if human else 0.0))
    return sorted(errors, key=lambda e: (-e.essay_bands_off, e.set_id, e.task, e.performance))


def error_lines(errors: list[ItemError], truth: Bands, raters: dict[str, list[Bands]]) -> list[str]:
    """Returns the essays furthest from the reference, and whether humans find them hard too."""
    essays: dict[ItemKey, list[ItemError]] = defaultdict(list)
    for e in errors:
        essays[e.set_id, e.task, e.performance].append(e)
    human = {}
    for key in essays:
        distances = [abs(r[key][c] - band) for r in raters.get(key[0], []) for c, band in truth[key].items()
                     if c in r.get(key, {})]
        human[key] = statistics.fmean(distances) if distances else 0.0
    model = {key: statistics.fmean(abs(e.bands_off) for e in found) for key, found in essays.items()}
    lines = []
    for key in list(essays)[:LISTED_ESSAYS]:
        signed = statistics.fmean(e.bands_off for e in essays[key])
        lines.append(f"    {key[0]} task {key[1]} performance {key[2]}: off by {model[key]:.2f} bands per criterion "
                     f"(signed {signed:+.2f}); human raters {human[key]:.2f}")
    try:
        link = statistics.correlation(list(model.values()), list(human.values()), method="ranked")
        lines.append(f"- are the model's hard essays hard for humans too? rank correlation {link:+.2f}")
    except statistics.StatisticsError:
        lines.append("- are the model's hard essays hard for humans too? cannot be said")
    return lines


def task_lines(errors: list[ItemError], levels: dict[ItemKey, str]) -> list[str]:
    """Returns the model's error by level and task."""
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    for e in errors:
        groups[levels[e.set_id, e.task, e.performance], e.task].append(e.bands_off)
    return [f"- {level} task {task}: n {len(off)}; exact {off.count(0) / len(off):.0%}; "
            f"mean difference {statistics.fmean(off):+.2f}" for (level, task), off in sorted(groups.items())]


def size_lines(truth: Bands, model: Bands) -> list[str]:
    """Returns the interval of the mean kappa that more essays like these would give."""
    essays = [found for key in truth
              if (found := pairs_by_criterion({key: model.get(key, {})}, {key: truth[key]}))]
    lines = []
    for size in (len(essays), *SAMPLE_SIZES):
        interval = mean_kappa_interval(essays, SEED, size=size)
        width = "undefined" if interval is None else f"+/- {(interval[1] - interval[0]) / 2:.2f}"
        lines.append(f"    {size} essays{' (as now)' if size == len(essays) else ''}: {width}")
    return lines


def references_of(cases: Iterable[Case]) -> Bands:
    """Returns the agreed reference bands of the essays."""
    found = {case.key: {c: band for c, band in case.bands.items() if band is not None} for case in cases}
    return {key: bands for key, bands in found.items() if bands}


def main(argv: Sequence[str] | None = None) -> int:
    """Analyses the model's scores, writes errors.csv and prints the summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path("outputs"), help="folder with the tables of `make data`")
    ap.add_argument("--scores", type=Path, default=Path("outputs/scores"), help="folder that `make score` wrote to")
    ap.add_argument("--model", required=True, help="the model whose scores to analyse")
    ap.add_argument("--context", default="examples", help="the context whose errors to list")
    args = ap.parse_args(argv)
    ratings = args.tables / "harmonised" / "ratings.csv"
    cases = read_cases(args.tables, read_humans(ratings))
    raters = read_raters(ratings)
    folder = scores_folder(args.scores, args.model)
    contexts = list(dict.fromkeys(row["context"] for row in iter_rows(folder / "scores.csv")))
    if args.context not in contexts:
        ap.error(f"--context must be one of {contexts}")
    models = {context: read_bands(folder / "scores.csv", context) for context in contexts}
    truth = references_of(cases)
    levels = {case.key: case.level for case in cases}
    by_level = {level: {key: bands for key, bands in truth.items() if levels[key] == level}
                for level in sorted(set(levels.values()))}
    rng = random.Random(SEED)

    print(f"# {args.model}: {len(cases)} essays")
    print("\n## the model among the human raters")
    for level, its_truth in by_level.items():
        print("\n".join(rater_lines(level, its_truth, raters, models, rng)))
    errors = item_errors(truth, models[args.context], raters)
    write_records(folder / "errors.csv", errors, columns_of(ItemError))
    print(f"\n## errors of model, {args.context}\n" + "\n".join(task_lines(errors, levels)))
    print(f"- the {LISTED_ESSAYS} essays furthest from the reference:")
    print("\n".join(error_lines(errors, truth, raters)))
    print(f"\n## half-width of the 95 % interval of the mean kappa, model, {args.context}")
    for level, its_truth in by_level.items():
        kappa = mean_kappa(pairs_by_criterion(models[args.context], its_truth).values())
        print(f"- {level}: mean kappa {kappa_text(kappa, None)}")
        print("\n".join(size_lines(its_truth, models[args.context])))
    print(f"\nSaved to {folder}/errors.csv (keep it on the server)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
