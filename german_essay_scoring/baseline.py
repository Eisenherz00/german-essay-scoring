"""Scores the essays with a traditional method: ridge regression on simple text features.

It is the yardstick for the language models, on the same essays and reference. Each
essay's band is predicted from the other essays of its level (leave one out), separately
for each criterion, and rounded to the nearest band. FEATURE_SETS are tried one by one.
The features and RIDGE_PENALTY are fixed in advance, because there are too few essays to
tune them.

scores.csv, written to --out, stays on the server. The printed summary holds counts and
agreement figures only, so it is safe to share.

Usage:
    make baseline
"""

import argparse
import math
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from german_essay_scoring.score_essays import (
    BANDS,
    Case,
    Score,
    agreement_lines,
    read_cases,
    read_humans,
)
from german_essay_scoring.tables import columns_of, write_records

MODEL = "ridge-regression"
RIDGE_PENALTY = 10.0
LONG_WORD = 7  # letters
CONNECTIVES = frozenset({
    "aber", "allerdings", "also", "andererseits", "außerdem", "bevor", "da", "damit", "danach", "dann", "dass",
    "denn", "deshalb", "deswegen", "doch", "einerseits", "falls", "jedoch", "nachdem", "ob", "obwohl", "schließlich",
    "sondern", "trotzdem", "während", "weil", "wenn", "zuerst",
})

type Vector = list[float]


def words_of(text: str) -> list[str]:
    """Returns the words of a text in lower case."""
    return [word.casefold() for word in re.findall(r"[^\W\d_]+", text)]


def sentence_count(text: str) -> int:
    """Returns the number of sentences, at least one."""
    return max(1, sum(1 for part in re.split(r"[.!?]+", text) if words_of(part)))


def length_features(text: str) -> Vector:
    """Returns the log of the number of words."""
    return [math.log(max(1, len(words_of(text))))]


def text_features(text: str) -> Vector:
    """Returns length, sentence length, word length, vocabulary range, and shares of long words and connectives."""
    words = words_of(text)
    total = max(1, len(words))
    connectives = {word.casefold() for word in CONNECTIVES}
    return [
        *length_features(text),
        len(words) / sentence_count(text),
        sum(map(len, words)) / total,
        len(set(words)) / math.sqrt(total),
        sum(len(word) >= LONG_WORD for word in words) / total,
        sum(word in connectives for word in words) / total,
    ]


FEATURE_SETS: dict[str, Callable[[str], Vector]] = {"length only": length_features, "text features": text_features}


def solve(matrix: list[Vector], right: Vector) -> Vector:
    """Solves a symmetric positive definite system of equations by elimination."""
    rows = [[*row, value] for row, value in zip(matrix, right, strict=True)]
    size = len(rows)
    for i in range(size):
        for j in range(i + 1, size):
            factor = rows[j][i] / rows[i][i]
            rows[j] = [b - factor * a for a, b in zip(rows[i], rows[j], strict=True)]
    solution = [0.0] * size
    for i in reversed(range(size)):
        known = sum(rows[i][j] * solution[j] for j in range(i + 1, size))
        solution[i] = (rows[i][size] - known) / rows[i][i]
    return solution


def ridge_prediction(train: list[Vector], targets: Vector, new: Vector) -> float:
    """Fits a ridge regression on standardised features and predicts one new value.

    Args:
        train: The feature vectors to learn from.
        targets: Their values.
        new: The feature vector to predict for.

    Returns:
        The prediction; the mean of the targets if no feature varies.
    """
    count = len(train)
    columns = list(zip(*train, strict=True))
    means = [sum(column) / count for column in columns]
    spreads = [math.sqrt(sum((x - m) ** 2 for x in column) / count) for column, m in zip(columns, means, strict=True)]

    def scaled(vector: Vector) -> Vector:
        """Returns a vector standardised on the training data; a feature that does not vary becomes 0."""
        return [(x - m) / s if s > 1e-12 else 0.0 for x, m, s in zip(vector, means, spreads, strict=True)]

    rows = [scaled(vector) for vector in train]
    centre = sum(targets) / count
    size = len(means)
    matrix = [[sum(row[i] * row[j] for row in rows) + (RIDGE_PENALTY if i == j else 0.0) for j in range(size)]
              for i in range(size)]
    right = [sum(row[i] * (y - centre) for row, y in zip(rows, targets, strict=True)) for i in range(size)]
    return centre + sum(w * x for w, x in zip(solve(matrix, right), scaled(new), strict=True))


def to_band(value: float) -> int:
    """Returns the band nearest to a predicted value."""
    return min(len(BANDS) - 1, max(0, math.floor(value + 0.5)))


def leave_one_out(cases: list[Case], criterion: str, vectors: list[Vector]) -> list[tuple[Case, int]]:
    """Predicts one criterion's band for each essay from all the others.

    Args:
        cases: The essays of one level.
        criterion: The criterion to predict.
        vectors: The features of each essay.

    Returns:
        (essay, predicted band) per essay with an agreed reference.
    """
    rated = [(case, vector, band) for case, vector in zip(cases, vectors, strict=True)
             if (band := case.bands.get(criterion)) is not None]
    predicted = []
    for i, (case, vector, _) in enumerate(rated):
        others = rated[:i] + rated[i + 1:]
        if others:
            value = ridge_prediction([v for _, v, _ in others], [float(b) for _, _, b in others], vector)
            predicted.append((case, to_band(value)))
    return predicted


def criteria_of(cases: list[Case]) -> list[str]:
    """Returns the criteria of the essays, in order."""
    return list(dict.fromkeys(criterion for case in cases for criterion in case.bands))


def essay_vectors(cases: list[Case], features: Callable[[str], Vector]) -> list[Vector]:
    """Returns each essay's text features and its task number, as one column per task."""
    tasks = sorted({case.key[1] for case in cases})
    return [[*features(case.text), *(float(case.key[1] == task) for task in tasks)] for case in cases]


def score_of(case: Case, criterion: str, band: int, *, model: str, context: str) -> Score:
    """Returns the score record of one band."""
    set_id, task, performance = case.key
    return Score(model=model, context=context, level=case.level, set_id=set_id, task=task, performance=performance,
                 criterion=criterion, band=band, reference=case.bands[criterion])


def score_level(cases: list[Case], name: str) -> list[Score]:
    """Predicts every band of one level's essays, each essay from all the others.

    Args:
        cases: The essays of one level.
        name: The entry of FEATURE_SETS to use.

    Returns:
        One score per essay and criterion with an agreed reference.
    """
    vectors = essay_vectors(cases, FEATURE_SETS[name])
    return [score_of(case, criterion, band, model=MODEL, context=name)
            for criterion in criteria_of(cases)
            for case, band in leave_one_out(cases, criterion, vectors)]


def main(argv: Sequence[str] | None = None) -> int:
    """Scores the essays with every feature set, writes scores.csv and prints the agreement."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", type=Path, default=Path("outputs"), help="folder with the tables of `make data`")
    ap.add_argument("--out", type=Path, default=Path("outputs/scores"))
    args = ap.parse_args(argv)
    humans = read_humans(args.tables / "harmonised" / "ratings.csv")
    cases = read_cases(args.tables, humans)
    scores = [score for name in FEATURE_SETS for level in sorted({case.level for case in cases})
              for score in score_level([case for case in cases if case.level == level], name)]
    out = args.out / MODEL
    out.mkdir(parents=True, exist_ok=True)
    write_records(out / "scores.csv", scores, columns_of(Score))
    print(f"# {len(cases)} essays scored with {MODEL}, each learned from the others of its level")
    print("\n## agreement with the reference (mean difference in bands; negative = stricter)")
    print("\n".join(agreement_lines(scores, humans)))
    print(f"\nSaved to {out}/scores.csv (keep it on the server)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
