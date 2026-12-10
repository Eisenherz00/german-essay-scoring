"""Corrects a language model's bands with the help of the other essays, and measures what it gains.

Two corrections, each learned per level and criterion from all essays but the one to
correct (leave one out):
- "shifted" adds the model's mean distance from the reference, then rounds;
- "hybrid" predicts the band by ridge regression from the model's band, the mean of its
  bands over the criteria, and the text features of `german_essay_scoring.baseline`.

In the "examples" context the model has seen reference bands of essays from other sets, so
there the essays are not fully independent of each other.

calibrated.csv is written next to the model's scores.csv and stays on the server. The
printed summary holds counts and agreement figures only, so it is safe to share.

Usage:
    make calibrate
"""

import argparse
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from german_essay_scoring.baseline import (
    criteria_of,
    essay_vectors,
    leave_one_out,
    score_of,
    text_features,
    to_band,
)
from german_essay_scoring.score_essays import (
    CONTEXTS,
    Case,
    Score,
    agreement_lines,
    essay_key,
    read_cases,
    read_humans,
    scores_folder,
)
from german_essay_scoring.tables import ItemKey, columns_of, iter_rows, write_records

type Bands = dict[ItemKey, dict[str, int]]  # essay -> criterion -> the model's band


def read_bands(path: Path, context: str) -> Bands:
    """Reads the bands a model gave in one context."""
    bands: Bands = defaultdict(dict)
    for row in iter_rows(path):
        if row["context"] == context:
            bands[essay_key(row)][row["criterion"]] = int(row["band"])
    return dict(bands)


def shifted(cases: list[Case], criterion: str, bands: Bands) -> list[tuple[Case, int]]:
    """Moves each essay's band by the mean distance of the other essays' bands from their reference."""
    rated = [(case, bands[case.key][criterion], reference) for case in cases
             if (reference := case.bands.get(criterion)) is not None]
    moved = []
    for i, (case, band, _) in enumerate(rated):
        others = rated[:i] + rated[i + 1:]
        if others:
            shift = sum(reference - given for _, given, reference in others) / len(others)
            moved.append((case, to_band(band + shift)))
    return moved


def hybrid(cases: list[Case], criterion: str, bands: Bands) -> list[tuple[Case, int]]:
    """Predicts each essay's band from the model's bands and the text features."""
    vectors = []
    for case, features in zip(cases, essay_vectors(cases, text_features), strict=True):
        given = bands[case.key]
        vectors.append([float(given[criterion]), sum(given.values()) / len(given), *features])
    return leave_one_out(cases, criterion, vectors)


def corrected_scores(cases: list[Case], bands: Bands, model: str, context: str) -> list[Score]:
    """Returns the scores of one level's essays as the model gave them and after each correction."""
    scores = []
    for criterion in criteria_of(cases):
        given = [(case, bands[case.key][criterion]) for case in cases if case.bands.get(criterion) is not None]
        for name, found in ((context, given), (f"{context}, shifted", shifted(cases, criterion, bands)),
                            (f"{context}, hybrid", hybrid(cases, criterion, bands))):
            scores += [score_of(case, criterion, band, model=model, context=name) for case, band in found]
    return scores


def main(argv: Sequence[str] | None = None) -> int:
    """Corrects the model's bands, writes calibrated.csv and prints the agreement.

    Returns:
        1 if the model has no bands for some essays, which are left out, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path("outputs"), help="folder with the tables of `make data`")
    ap.add_argument("--scores", type=Path, default=Path("outputs/scores"), help="folder that `make score` wrote to")
    ap.add_argument("--model", required=True, help="the model whose bands to correct")
    ap.add_argument("--context", choices=list(CONTEXTS), default="examples")
    args = ap.parse_args(argv)
    humans = read_humans(args.tables / "harmonised" / "ratings.csv")
    folder = scores_folder(args.scores, args.model)
    bands = read_bands(folder / "scores.csv", args.context)
    every = read_cases(args.tables, humans)
    cases = [case for case in every if case.key in bands]
    scores = [score for level in sorted({case.level for case in cases})
              for score in corrected_scores([c for c in cases if c.level == level], bands, args.model, args.context)]
    write_records(folder / "calibrated.csv", scores, columns_of(Score))
    print(f"# bands of {args.model} corrected for {len(cases)} of {len(every)} essays")
    print("\n## agreement with the reference (mean difference in bands; negative = stricter)")
    print("\n".join(agreement_lines(scores, humans)))
    print(f"\nSaved to {folder}/calibrated.csv (keep it on the server)")
    return 1 if len(cases) < len(every) else 0


if __name__ == "__main__":
    sys.exit(main())
