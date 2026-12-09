"""Builds every data table in one run: ratings, essays, task prompts and reference documents.

Runs, in order, harmonise.py, extract_essays.py, extract_tasks.py and
extract_documents.py, writing to <out>/harmonised, <out>/essays, <out>/tasks and
<out>/documents. A step whose config table ([essays], [tasks], [documents]) is absent
is skipped. Every step prints counts only, so the whole output is safe to share.

The data folder is --root, else the config's top-level data_root key. With
--synthetic DIR, it first writes synthetic data to DIR and builds from that instead,
for development without the real data.

Usage:
    python scripts/build_data.py --config private/config.toml --out outputs
    python scripts/build_data.py --config private/config.toml --synthetic private/synthetic --out private/out
"""

import argparse
import sys
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import extract_documents
import extract_essays
import extract_tasks
import harmonise
import make_synthetic


@dataclass(frozen=True, kw_only=True)
class Step:
    """One build step: its name, the config table it needs, and how to run it."""

    name: str
    table: str | None
    run: Callable[[list[str]], int]
    args: Callable[[Path, Path, Path], list[str]]  # (config, root, out) -> argv


STEPS = (
    Step(name="harmonised", table=None, run=harmonise.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "harmonised")]),
    Step(name="essays", table="essays", run=extract_essays.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "essays"),
                               "--ratings", str(o / "harmonised" / "ratings.csv")]),
    Step(name="tasks", table="tasks", run=extract_tasks.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "tasks"),
                               "--ratings", str(o / "harmonised" / "ratings.csv")]),
    Step(name="documents", table="documents", run=extract_documents.main,
         args=lambda c, r, o: ["--config", str(c), "--root", str(r), "--out", str(o / "documents")]),
)


def data_root(args: argparse.Namespace, raw: dict) -> Path:
    """Returns the folder to build from: --synthetic, else --root, else data_root in the config.

    Raises:
        SystemExit: If none of them is given.
    """
    if args.synthetic:
        return args.synthetic
    if args.root:
        return args.root
    if "data_root" in raw:
        return Path(raw["data_root"])
    raise SystemExit("build_data: give --root, --synthetic, or data_root in the config")


def main(argv: Sequence[str] | None = None) -> int:
    """Runs every configured step; returns 1 if any step reported a problem."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config")
    ap.add_argument("--root", type=Path, help="data folder (default: data_root in the config)")
    ap.add_argument("--synthetic", type=Path, help="write synthetic data here and build from it")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args(argv)
    raw = tomllib.loads(args.config.read_text(encoding="utf-8"))
    root = data_root(args, raw)
    if args.synthetic:
        print("## synthetic data")
        make_synthetic.main(["--config", str(args.config), "--out", str(args.synthetic)])
    failed = []
    for step in STEPS:
        print(f"\n## {step.name}")
        if step.table and step.table not in raw:
            print(f"skipped: no [{step.table}] table in the config")
            continue
        if step.run(step.args(args.config, root, args.out)) != 0:
            failed.append(step.name)
    print(f"\n## done: built from {'synthetic data' if args.synthetic else 'the data folder'} into {args.out}/"
          + (f"; steps reporting problems: {', '.join(failed)}" if failed else "; no step reported problems"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
