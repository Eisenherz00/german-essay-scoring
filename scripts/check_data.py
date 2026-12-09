"""Checks the built tables for extraction and linking mistakes (run on the server, after build_data.py).

- Text: each essay reads the same in stored order and in page order, and holds no
  broken characters, overlong words or duplicates of another essay.
- Tasks: each essay shares more telling words with its own task prompt than with the
  level's other prompts.
- Ratings: in every file the reference and the raters agree on which items are
  better; in every set the years agree with each other; the reference's essay numbers
  fit the raters better than any other order.
- Pairing: within a task, longer essays tend to get more points. This is a weak hint,
  which a wrong pairing of essays and ratings would remove.

The output holds counts, correlations and item ids only, so it is safe to share.

Usage:
    python scripts/check_data.py --config private/config.toml --tables outputs
"""

import argparse
import csv
import difflib
import itertools
import math
import re
import statistics
import sys
import tomllib
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

from extract_essays import EssayLayout, essay_text, load_layout
from show_pdf import layout_page_texts

BROKEN = re.compile("�|\\(cid:|[\x00-\x08-]")
MAX_WORD_LENGTH = 30
STEM_LENGTH = 6
TELLING_WORD = re.compile(r"[a-zäöüß]{4,}")

type Row = dict[str, str]
type ItemKey = tuple[str, str, str]  # task, performance, criterion


def read_rows(path: Path) -> list[Row]:
    """Returns the rows of a CSV table."""
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def essay_id(row: Row) -> str:
    """Returns an essay's short id, set/task.performance."""
    return f"{row['set_id']}/{row['task']}.{row['performance']}"


def listed(ids: list[str]) -> str:
    """Returns a count followed by the ids it counts."""
    return f"{len(ids)}" + (f" ({', '.join(ids)})" if ids else "")


# --- text -----------------------------------------------------------------------

def same_letters_in_order(left: str, right: str) -> bool:
    """Tells whether two readings match once all whitespace is removed."""
    return "".join(left.split()) == "".join(right.split())


def page_order_text(path: Path, layout: EssayLayout) -> str:
    """Returns an essay read in page order, without its header lines."""
    pages = ["\n".join(" ".join(line.split()) for line in page.splitlines())
             for page in layout_page_texts(path)]
    return essay_text(pages, layout)[0]


def reading_difference(stored: str, page_order: str) -> str:
    """Describes by counts how two readings differ: letters in only one of them, and similarity."""
    left, right = "".join(stored.split()), "".join(page_order.split())
    only_left = (Counter(left) - Counter(right)).total()
    only_right = (Counter(right) - Counter(left)).total()
    similarity = difflib.SequenceMatcher(None, left, right, autojunk=False).ratio()
    return (f"letters {len(left)}, only in stored order {only_left}, only in page order {only_right}, "
            f"similarity {similarity:.2f}")


def text_lines(essays: list[Row], root: Path, layout: EssayLayout) -> list[str]:
    """Returns the text checks' summary lines."""
    base = root / layout.subdir
    readings = [(e, page_order_text(base / e["source_file"], layout)) for e in essays]
    reordered = [(e, other) for e, other in readings if not same_letters_in_order(e["text"], other)]
    broken = [essay_id(e) for e in essays if BROKEN.search(e["text"])]
    long_words = [essay_id(e) for e in essays if any(len(w) > MAX_WORD_LENGTH for w in e["text"].split())]
    copies = Counter(" ".join(e["text"].split()) for e in essays)
    duplicates = [essay_id(e) for e in essays if copies[" ".join(e["text"].split())] > 1]
    return [f"- essays {len(essays)}",
            f"- reading differs between stored and page order: {len(reordered)}",
            *[f"    {essay_id(e)}: {reading_difference(e['text'], other)}" for e, other in reordered],
            f"- broken characters: {listed(broken)}",
            f"- words over {MAX_WORD_LENGTH} letters: {listed(long_words)}",
            f"- same text as another essay: {listed(duplicates)}"]


# --- tasks ----------------------------------------------------------------------

def stems(text: str) -> set[str]:
    """Returns the crude stems of a text's longer words."""
    return {word[:STEM_LENGTH] for word in TELLING_WORD.findall(text.lower())}


def best_prompts(essay: str, prompts: list[str]) -> list[str]:
    """Returns the prompts an essay shares the most telling words with; several on a tie.

    A word counts for more the fewer prompts hold it, and for nothing if all do.
    """
    by_prompt = {p: stems(p) for p in prompts}
    spread = Counter(stem for found in by_prompt.values() for stem in found)
    essay_stems = stems(essay)
    score = {p: sum(math.log(len(prompts) / spread[s]) for s in sorted(found & essay_stems))
             for p, found in by_prompt.items()}
    top = max(score.values())
    return [p for p in prompts if math.isclose(score[p], top)]


def task_lines(essays: list[Row], tasks: list[Row]) -> list[str]:
    """Returns the task checks' summary lines."""
    prompt_of = {(t["set_id"], t["task"]): t["text"] for t in tasks}
    prompts: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        # Two sheets can print one prompt with different line breaks or dashes.
        if stems(t["text"]) not in [stems(p) for p in prompts[t["level"]]]:
            prompts[t["level"]].append(t["text"])
    matched, unclear, other, missing = 0, [], [], []
    for e in essays:
        own = prompt_of.get((e["set_id"], e["task"]))
        if not own:
            missing.append(essay_id(e))
            continue
        best = best_prompts(e["text"], prompts[e["level"]])
        best_stems = [stems(p) for p in best]
        if best_stems == [stems(own)]:
            matched += 1
        elif stems(own) in best_stems:
            unclear.append(essay_id(e))
        else:
            other.append(essay_id(e))
    return [f"- distinct prompts by level: { {k: len(v) for k, v in sorted(prompts.items())} }",
            f"- closest to the own prompt: {matched} of {len(essays)}",
            f"- tied with another prompt: {listed(unclear)}",
            f"- closer to another prompt: {listed(other)}",
            f"- no prompt: {listed(missing)}"]


# --- ratings --------------------------------------------------------------------

def correlation(left: dict[ItemKey, float], right: dict[ItemKey, float]) -> str:
    """Returns the Pearson correlation over the shared items as text, or "n/a"."""
    shared = sorted(left.keys() & right.keys())
    try:
        value = statistics.correlation([left[k] for k in shared], [right[k] for k in shared])
    except statistics.StatisticsError:
        return "n/a"
    return f"{value:.2f}"


def mean_bands(ratings: list[Row]) -> dict[ItemKey, float]:
    """Returns the mean band of each item."""
    bands: dict[ItemKey, list[int]] = defaultdict(list)
    for r in ratings:
        bands[r["task"], r["performance"], r["criterion"]].append(int(r["band"]))
    return {item: statistics.fmean(values) for item, values in bands.items()}


def rating_lines(ratings: list[Row]) -> list[str]:
    """Returns, per set and year, how item means correlate with the reference and the other years."""
    raters: dict[tuple[str, str], list[Row]] = defaultdict(list)
    reference: dict[tuple[str, str], list[Row]] = defaultdict(list)
    for r in ratings:
        (reference if r["is_reference"] == "1" else raters)[r["set_id"], r["year"]].append(r)
    means = {key: mean_bands(rows) for key, rows in raters.items()}
    references = {key: mean_bands(rows) for key, rows in reference.items()}
    lines = []
    for set_id, year in sorted(means):
        others = [f"{y} {correlation(means[set_id, year], means[s, y])}"
                  for s, y in sorted(means) if s == set_id and y != year]
        lines.append(f"- {set_id} {year}: raters vs reference "
                     f"{correlation(means[set_id, year], references.get((set_id, year), {}))}; "
                     f"raters vs other years: {', '.join(others) or 'none'}")
    return lines


def order_lines(ratings: list[Row]) -> list[str]:
    """Returns, per set, year and task, whether renumbering the reference's essays would fit the raters better.

    A much better fit under another order hints that the reference's essay numbers are mixed up.
    """
    tasks: dict[tuple[str, str, str], dict[str, list[Row]]] = defaultdict(lambda: {"0": [], "1": []})
    for r in ratings:
        tasks[r["set_id"], r["year"], r["task"]][r["is_reference"]].append(r)
    lines = []
    for (set_id, year, task), rows in sorted(tasks.items()):
        means, reference = mean_bands(rows["0"]), mean_bands(rows["1"])
        shared = means.keys() & reference.keys()
        if not shared:
            continue
        gaps = [means[k] - reference[k] for k in sorted(shared)]
        numbers = sorted({k[1] for k in reference})
        fits = {order: order_gap(means, reference, dict(zip(numbers, order, strict=True)))
                for order in itertools.permutations(numbers)}
        best = min(fits, key=fits.__getitem__)
        lines.append(f"- {set_id} {year} task {task}: raters minus reference {statistics.fmean(gaps):+.2f} bands; "
                     f"mean distance as given {fits[tuple(numbers)]:.2f}, best {fits[best]:.2f} "
                     f"with order {','.join(best)}; items a band or more apart "
                     f"{sum(abs(g) >= 1 for g in gaps)} of {len(gaps)}")
    return lines


def order_gap(means: dict[ItemKey, float], reference: dict[ItemKey, float], renumber: dict[str, str]) -> float:
    """Returns the mean band distance of raters and reference with the reference's essays renumbered."""
    moved = {(t, renumber[p], c): band for (t, p, c), band in reference.items()}
    shared = sorted(means.keys() & moved.keys())
    return statistics.fmean(abs(means[k] - moved[k]) for k in shared) if shared else math.inf


def pairing_line(essays: list[Row], ratings: list[Row]) -> str:
    """Returns how often the longer of two essays on one task has the higher mean points."""
    points: dict[tuple[str, str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in ratings:
        if r["is_reference"] != "1":
            points[r["set_id"], r["task"], r["performance"]][r["criterion"]].append(float(r["points"]))
    total = {key: sum(statistics.fmean(v) for v in by_criterion.values())
             for key, by_criterion in points.items()}
    groups: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for e in essays:
        key = (e["set_id"], e["task"], e["performance"])
        if key in total:
            groups[e["set_id"], e["task"]].append((int(e["words"]), total[key]))
    pairs = [(a, b) for group in groups.values() for a, b in itertools.combinations(group, 2)
             if a[0] != b[0] and a[1] != b[1]]
    agree = sum((a[0] > b[0]) == (a[1] > b[1]) for a, b in pairs)
    return f"- the longer essay has more points in {agree} of {len(pairs)} pairs (a wrong pairing gives about half)"


def main(argv: Sequence[str] | None = None) -> int:
    """Runs every check and prints its summary."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config")
    ap.add_argument("--tables", type=Path, default=Path("outputs"), help="folder build_data.py wrote to")
    ap.add_argument("--root", type=Path, help="data folder (default: data_root in the config)")
    args = ap.parse_args(argv)
    root = args.root or Path(tomllib.loads(args.config.read_text(encoding="utf-8"))["data_root"])
    essays = read_rows(args.tables / "essays" / "essays.csv")
    tasks = read_rows(args.tables / "tasks" / "tasks.csv")
    ratings = read_rows(args.tables / "harmonised" / "ratings.csv")
    sections = {"essay text": text_lines(essays, root, load_layout(args.config)),
                "essays vs task prompts": task_lines(essays, tasks),
                "ratings": rating_lines(ratings),
                "reference essay order": order_lines(ratings),
                "essays vs ratings": [pairing_line(essays, ratings)]}
    for title, lines in sections.items():
        print(f"## {title}", *lines, "", sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
