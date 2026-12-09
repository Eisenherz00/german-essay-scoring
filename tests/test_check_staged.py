"""Tests for german_essay_scoring.check_staged, the pre-commit hook that keeps data out of commits."""

import subprocess
from pathlib import Path

import pytest

from german_essay_scoring import check_staged
from german_essay_scoring.check_staged import data_files, find_hits, fold, load_terms, parse_diff

A_DIFF = """diff --git a/notes.md b/notes.md
new file mode 100644
--- /dev/null
+++ b/notes.md
@@ -0,0 +1,2 @@
+first line
++ starts with a plus
diff --git a/old.md b/old.md
--- a/old.md
+++ /dev/null
@@ -1 +0,0 @@
-removed line
"""


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Müller", "mueller"), ("MUELLER", "mueller"), ("Straße", "strasse"), ("Müller", "mueller")],
    ids=["umlaut", "upper-case-transliteration", "sharp-s", "decomposed-umlaut"],
)
def test_fold_gives_one_spelling(text: str, expected: str) -> None:
    """Folds case, Unicode form, sharp s and umlauts into one spelling."""
    folded = fold(text)

    assert folded == expected


def test_load_terms_skips_blank_lines_and_comments(tmp_path: Path) -> None:
    """Reads one folded term per line, ignoring blank lines and comments."""
    denylist = tmp_path / "denylist.txt"
    denylist.write_text("# names\n\n  Müller \nSchmidt\n", encoding="utf-8")

    terms = load_terms(denylist)

    assert terms == ["mueller", "schmidt"]


def test_parse_diff_returns_added_lines_with_their_file() -> None:
    """Returns every added line, including one that starts with a plus, and no removed line."""
    additions = parse_diff(A_DIFF)

    assert additions == [("notes.md", "first line"), ("notes.md", "+ starts with a plus")]


@pytest.mark.parametrize(
    ("line", "expected"),
    [("Brief an Herrn MÜLLER", [("a.py", "mueller")]), ("Brief an Herrn Mueller", [("a.py", "mueller")]),
     ("Brief an Herrn Maier", [])],
    ids=["upper-case-umlaut", "transliterated", "other-name"],
)
def test_find_hits_matches_any_spelling(line: str, expected: list[tuple[str, str]]) -> None:
    """Finds a term whatever its case and umlaut spelling."""
    hits = find_hits([("a.py", line)], ["mueller"])

    assert hits == expected


def test_data_files_picks_data_extensions() -> None:
    """Picks spreadsheets, PDFs and tables in any letter case, and leaves code alone."""
    names = data_files(["a.py", "data/r.XLSX", "x/essay.pdf", "t.csv", "README.md"])

    assert names == ["data/r.XLSX", "x/essay.pdf", "t.csv"]


def git(repo: Path, *args: str) -> None:
    """Runs a git command in repo."""
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Creates an empty git repository with a denylist and makes it the working directory."""
    git(tmp_path, "init", "-q")
    (tmp_path / "private").mkdir()
    (tmp_path / "private" / "denylist.txt").write_text("Müller\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [("notes.md", "ok\n", 0), ("notes.md", "von Mueller\n", 1), ("mueller.md", "ok\n", 1),
     ("table.csv", "a,b\n", 1)],
    ids=["clean", "term-in-line", "term-in-file-name", "data-file"],
)
def test_hook_blocks_terms_and_data_files(repo: Path, name: str, content: str, expected: int) -> None:
    """Returns 1 for a staged term or data file and 0 for a clean change."""
    (repo / name).write_text(content, encoding="utf-8")
    git(repo, "add", "-f", name)

    code = check_staged.main([])

    assert code == expected
