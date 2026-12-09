"""Builds every data table in one run: ratings, essays, task prompts and reference documents.

Runs, in order, harmonise, extract_essays, extract_tasks and extract_documents,
writing to <out>/harmonised, <out>/essays, <out>/tasks and <out>/documents. A step whose
config part is absent is skipped. Every step prints counts only, so the whole output is
safe to share.

The data folder is --root, else the config's data_root. With --synthetic DIR, it first
writes synthetic data to DIR and builds from that instead, for development without the
real data.

Usage:
    python -m german_essay_scoring.build_data --config private/config.toml --out outputs
    python -m german_essay_scoring.build_data --config private/config.toml --synthetic private/synthetic \\
        --out private/out
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from german_essay_scoring import extract_documents, extract_essays, extract_tasks, harmonise, make_synthetic
from german_essay_scoring.config import Config, load_config


@dataclass(frozen=True, kw_only=True)
class Step:
    """One build step: its name, the config part it needs, and how to run it."""

    name: str
    part: str  # how the config names the part, for the skip message
    configured: Callable[[Config], bool]
    run: Callable[[list[str]], int]
    args: Callable[[Path, Path, Path], list[str]]  # (config, root, out) -> argv


STEPS = (
    Step(name="harmonised", part="[[files]] tables", configured=lambda c: c.ratings is not None,
         run=harmonise.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "harmonised")]),
    Step(name="essays", part="[essays] table", configured=lambda c: c.essays is not None,
         run=extract_essays.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "essays"),
                               "--ratings", str(o / "harmonised" / "ratings.csv")]),
    Step(name="tasks", part="[tasks] table", configured=lambda c: c.tasks is not None,
         run=extract_tasks.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "tasks"),
                               "--ratings", str(o / "harmonised" / "ratings.csv")]),
    Step(name="documents", part="[documents] table", configured=lambda c: c.documents is not None,
         run=extract_documents.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "documents")]),
)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs every configured step; returns 1 if any step reported a problem."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config")
    ap.add_argument("--root", type=Path, help="data folder (default: data_root in the config)")
    ap.add_argument("--synthetic", type=Path, help="write synthetic data here and build from it")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args(argv)
    config = load_config(args.config)
    root = args.synthetic or args.root or config.data_root
    if root is None:
        raise SystemExit("build_data: give --root, --synthetic, or data_root in the config")
    if args.synthetic:
        print("## synthetic data")
        make_synthetic.main(["--config", str(args.config), "--out", str(args.synthetic)])
    failed = []
    for step in STEPS:
        print(f"\n## {step.name}")
        if not step.configured(config):
            print(f"skipped: no {step.part} in the config")
            continue
        if step.run(step.args(args.config, root, args.out)) != 0:
            failed.append(step.name)
    print(f"\n## done: built from {'synthetic data' if args.synthetic else 'the data folder'} into {args.out}/"
          + (f"; steps reporting problems: {', '.join(failed)}" if failed else "; no step reported problems"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
