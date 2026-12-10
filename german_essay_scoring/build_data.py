"""Builds every data table in one run: ratings, essays, task prompts and reference documents.

Every step is rule-based; for the essays, an open source model's reading is compared with the rules.
The tables go to <out>/harmonised, <out>/essays, <out>/tasks and <out>/documents. A step
whose config part is absent is skipped. Every step prints counts, ids and file names
only, so the output is safe to share.

The data folder is --root, else the config's data_root.

Usage:
    make data
"""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from german_essay_scoring import extract_documents, extract_essays, extract_tasks, harmonise
from german_essay_scoring.config import load_config
from german_essay_scoring.model import Generate, load_model


def main(argv: Sequence[str] | None = None, load: Callable[[str], Generate] = load_model) -> int:
    """Runs every configured step.

    Args:
        argv: Command-line arguments.
        load: Turns a model id into the function that answers prompts.

    Returns:
        1 if any step reported a problem, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True, help="private TOML config")
    ap.add_argument("--model", required=True, help="Hugging Face id of a downloaded model")
    ap.add_argument("--root", type=Path, help="data folder (default: data_root in the config)")
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    args = ap.parse_args(argv)
    config = load_config(args.config)
    root = args.root or config.data_root
    if root is None:
        raise SystemExit("build_data: give --root, or data_root in the config")

    common = ["--config", str(args.config), "--root", str(root)]
    ratings = ["--ratings", str(args.out / "harmonised" / "ratings.csv")] if config.ratings else []

    def argv_for(name: str, *extra: str) -> list[str]:
        """Returns a step's arguments, with its own output folder."""
        return [*common, "--out", str(args.out / name), *extra]

    steps: tuple[tuple[str, bool, Callable[[], int]], ...] = (
        ("harmonised", config.ratings is not None, lambda: harmonise.main(argv_for("harmonised"))),
        ("essays", config.essays is not None,
         lambda: extract_essays.main(argv_for("essays", "--model", args.model, *ratings), load)),
        ("tasks", config.tasks is not None, lambda: extract_tasks.main(argv_for("tasks", *ratings))),
        ("documents", config.documents is not None, lambda: extract_documents.main(argv_for("documents"))),
    )
    failed = []
    for name, configured, run in steps:
        print(f"\n## {name}")
        if not configured:
            print("skipped: not in the config")
        elif run() != 0:
            failed.append(name)
    print(f"\n## done: tables in {args.out}/; "
          + (f"steps reporting problems: {', '.join(failed)}" if failed else "no step reported problems"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
