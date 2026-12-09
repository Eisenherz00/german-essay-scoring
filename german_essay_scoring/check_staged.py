"""Blocks a commit that stages a data file or a term from a private denylist.

Used as a git pre-commit hook (`make hook` installs it). It blocks:
- staged files with a data extension (DATA_SUFFIXES), even when forced past .gitignore;
- added lines and file names that hold a denylisted term.

The denylist is a text file with one term per line (blank lines and lines starting with
"#" are ignored), kept outside version control, by default at private/denylist.txt.
Terms match regardless of case, Unicode form and umlaut spelling ("Müller" matches
"MUELLER"). Without a denylist the term check warns and lets the commit pass.
"""

import argparse
import subprocess
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

DEFAULT_DENYLIST = Path("private/denylist.txt")
DATA_SUFFIXES = frozenset({".csv", ".tsv", ".xls", ".xlsx", ".xlsm", ".pdf", ".doc", ".docx"})
UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})

type Addition = tuple[str, str]  # file, added text


def fold(text: str) -> str:
    """Returns text in one comparable spelling: NFKC, case-folded (ß -> ss), umlauts as ae/oe/ue."""
    return unicodedata.normalize("NFKC", text).casefold().translate(UMLAUTS)


def load_terms(path: Path) -> list[str]:
    """Reads the denylist terms, folded.

    Args:
        path: The denylist file.

    Returns:
        The terms, without blank lines and comments.
    """
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [fold(line) for line in lines if line and not line.startswith("#")]


def parse_diff(diff: str) -> list[Addition]:
    """Returns (file, line) for every added line of a `git diff -U0` output, including lines that start with "++"."""
    found = []
    current, in_hunk = "", False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            in_hunk = False
        elif line.startswith("@@"):
            in_hunk = True
        elif not in_hunk and line.startswith("+++ "):
            current = line.removeprefix("+++ ").removeprefix("b/")
        elif in_hunk and line.startswith("+"):
            found.append((current, line[1:]))
    return found


def staged_changes() -> tuple[list[str], str]:
    """Returns the staged file names and the staged diff without context lines."""
    names = subprocess.run(["git", "diff", "--cached", "--name-only", "--no-renames"],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    diff = subprocess.run(["git", "diff", "--cached", "-U0", "--no-color", "--no-renames"],
                          capture_output=True, text=True, check=True).stdout
    return names, diff


def data_files(names: list[str]) -> list[str]:
    """Returns the names that have a data extension."""
    return [n for n in names if PurePosixPath(n).suffix.lower() in DATA_SUFFIXES]


def find_hits(additions: list[Addition], terms: list[str]) -> list[tuple[str, str]]:
    """Returns (file, term) for every denylisted term found in the additions."""
    return sorted({(f, t) for f, text in additions for t in terms if t in fold(text)})


def main(argv: Sequence[str] | None = None) -> int:
    """Checks the staged changes and returns 1 if a data file or a denylisted term is found."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--denylist", type=Path, default=DEFAULT_DENYLIST)
    args = ap.parse_args(argv)
    names, diff = staged_changes()
    problems = [f"check_staged: data file {name}" for name in data_files(names)]
    if args.denylist.is_file():
        additions = [(name, name) for name in names] + parse_diff(diff)
        problems += [f"check_staged: '{term}' in {file}"
                     for file, term in find_hits(additions, load_terms(args.denylist))]
    else:
        print(f"check_staged: no denylist at {args.denylist}; terms not checked", file=sys.stderr)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print("check_staged: commit blocked; unstage data files, remove the terms or move them to the "
              "private config", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
