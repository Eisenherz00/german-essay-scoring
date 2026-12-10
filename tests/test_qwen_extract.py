"""Tests for german_essay_scoring.qwen_extract with a fake model on one toy essay."""

from pathlib import Path

import pytest

from german_essay_scoring import make_synthetic, qwen_extract
from german_essay_scoring.qwen_extract import Generate, header_numbers, word_changes
from german_essay_scoring.tables import read_rows

TOY_CONFIG = """
[essays]
subdir = "essays"
file_pattern = 'Task (?P<task>\\d+)_Example (?P<performance>\\d+)\\.pdf$'
heading_pattern = '^Task \\d+$'
level_pattern = '^(?P<level>L\\d)_'
"""
GOOD_ANSWER = '{"header_lines": [1]}'


def run(tmp_path: Path, answer: str) -> int:
    """Runs the step on one toy essay with a model that always gives the same answer."""
    folder = tmp_path / "data" / "essays" / "L1_a"
    folder.mkdir(parents=True)
    make_synthetic.write_text_pdf(folder / "Task 1_Example 2.pdf", ["Task 1", "ich gehen Haus"])
    config = tmp_path / "config.toml"
    config.write_text(TOY_CONFIG, encoding="utf-8")

    def load(name: str) -> Generate:
        return lambda prompt: answer

    return qwen_extract.main(["--config", str(config), "--root", str(tmp_path / "data"),
                              "--out", str(tmp_path / "out")], load)


def test_essay_is_written_without_the_header_line(tmp_path: Path) -> None:
    """Writes the learner's text unchanged, under the ids of the file name."""
    run(tmp_path, GOOD_ANSWER)

    rows = read_rows(tmp_path / "out" / "essays.csv")

    assert [(r["set_id"], r["task"], r["performance"], r["text"]) for r in rows] == [
        ("L1_a", "1", "2", "ich gehen Haus")]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [(GOOD_ANSWER, "RESULT: OK"), ('{"header_lines": []}', "0 essay words lost, 2 extra words kept"),
     ('{"header_lines": [2]}', "3 essay words lost, 2 extra words kept"), ("sorry", "no usable answer")],
    ids=["right", "header-kept", "essay-dropped", "unusable"],
)
def test_summary_reports_the_outcome(tmp_path: Path, capsys: pytest.CaptureFixture[str], answer: str,
                                     expected: str) -> None:
    """Names what went wrong with an essay."""
    run(tmp_path, answer)

    printed = capsys.readouterr().out

    assert expected in printed


def test_summary_never_prints_the_essay(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Keeps the text out of the summary even when the essay differs."""
    run(tmp_path, '{"header_lines": []}')

    printed = capsys.readouterr().out

    assert "Haus" not in printed


@pytest.mark.parametrize(
    ("answer", "expected"), [(GOOD_ANSWER, 0), ('{"header_lines": []}', 1), ("sorry", 1)],
    ids=["right", "header-kept", "unusable"],
)
def test_exit_code_reports_problems(tmp_path: Path, answer: str, expected: int) -> None:
    """Returns 0 only when every essay equals the rule-based one."""
    code = run(tmp_path, answer)

    assert code == expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [('```json\n{"header_lines": [1, 2]}\n```', {1, 2}), ('{"header_lines": []}', set()), ("", None),
     ("prose", None), ('{"lines": [1]}', None), ('{"header_lines": ["1"]}', None),
     ('{"header_lines": [4]}', None), ('{"header_lines": [1, 2, 3]}', None), ('{"header_lines": [1', None)],
    ids=["fenced", "no-header", "empty", "prose", "wrong-key", "text-number", "no-such-line", "all-lines", "cut-off"],
)
def test_header_numbers_accepts_only_possible_lines(answer: str, expected: set[int] | None) -> None:
    """Reads line numbers from a three-line text and rejects impossible answers."""
    numbers = header_numbers(answer, 3)

    assert numbers == expected


@pytest.mark.parametrize(
    ("model", "expected"), [("ich\nhabe Zeit", (0, 0)), ("ich Zeit", (1, 0)), ("Modul A ich habe Zeit", (0, 2))],
    ids=["line-break-only", "lost", "extra"],
)
def test_word_changes_counts_lost_and_extra_words(model: str, expected: tuple[int, int]) -> None:
    """Counts lost and extra words and ignores line breaks."""
    counts = word_changes("ich habe Zeit", model)

    assert counts == expected
