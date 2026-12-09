"""Blocks a commit whose staged changes contain a term from a private denylist.

Used as a git pre-commit hook. The denylist is a text file with one term per line
(case-insensitive; blank lines and lines starting with "#" are ignored), kept outside
version control, by default at private/denylist.txt. Without a denylist the check
warns and lets the commit pass.

Install:
    printf '#!/bin/sh\\nexec .venv/bin/python scripts/check_staged.py\\n' > .git/hooks/pre-commit
    chmod +x .git/hooks/pre-commit
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_DENYLIST = Path("private/denylist.txt")


def load_terms(path: Path) -> list[str]:
    """Reads the denylist terms, lower-cased.

    Args:
        path: The denylist file.

    Returns:
        The terms, without blank lines and comments.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    return [t.strip().lower() for t in lines if t.strip() and not t.strip().startswith("#")]


def staged_additions() -> list[tuple[str, str]]:
    """Returns (file, line) for every added line and every file name in the staged diff."""
    names = subprocess.run(["git", "diff", "--cached", "--name-only"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    diff = subprocess.run(["git", "diff", "--cached", "-U0", "--no-color"],
                          capture_output=True, text=True, check=True).stdout
    found = [(name, name) for name in names]
    current = ""
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("+") and not line.startswith("+++"):
            found.append((current, line[1:]))
    return found


def find_hits(additions: list[tuple[str, str]], terms: list[str]) -> list[tuple[str, str]]:
    """Returns (file, term) for every denylisted term found in the additions."""
    return sorted({(f, t) for f, line in additions for t in terms if t in line.lower()})


def main(argv: Sequence[str] | None = None) -> int:
    """Checks the staged changes and returns 1 if any denylisted term is found."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--denylist", type=Path, default=DEFAULT_DENYLIST)
    args = ap.parse_args(argv)
    if not args.denylist.is_file():
        print(f"check_staged: no denylist at {args.denylist}; commit not checked", file=sys.stderr)
        return 0
    hits = find_hits(staged_additions(), load_terms(args.denylist))
    for file, term in hits:
        print(f"check_staged: '{term}' in {file}", file=sys.stderr)
    if hits:
        print("check_staged: commit blocked; remove the terms or move them to the private config",
              file=sys.stderr)
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
