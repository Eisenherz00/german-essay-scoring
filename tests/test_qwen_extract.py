"""Tests for german_essay_scoring.qwen_extract with a fake model on one toy essay."""

import json
from pathlib import Path

import pytest

from german_essay_scoring import make_synthetic, qwen_extract
from german_essay_scoring.extract_essays import Essay
from german_essay_scoring.qwen_extract import Generate, changed_words, parse_answer
from german_essay_scoring.tables import read_rows

TOY_CONFIG = """
[essays]
subdir = "essays"
file_pattern = 'Task (?P<task>\\d+)_Example (?P<performance>\\d+)\\.pdf$'
heading_pattern = '^Task \\d+$'
level_pattern = '^(?P<level>L\\d)_'
"""
RULE_ESSAY = Essay(level="L1", set_id="L1_a", task=1, performance=2, source_file="L1_a/x.pdf", pages=1,
                   words=2, header_lines=0, text="ich habe")
GOOD_ANSWER = json.dumps({"task": 1, "performance": 2, "text": "ich gehen Haus"})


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


def test_usable_answer_is_written_to_the_table(tmp_path: Path) -> None:
    """Writes the model's text under the essay's key."""
    run(tmp_path, GOOD_ANSWER)

    rows = read_rows(tmp_path / "out" / "essays.csv")

    assert [(r["set_id"], r["task"], r["performance"], r["text"]) for r in rows] == [
        ("L1_a", "1", "2", "ich gehen Haus")]


def test_summary_counts_a_corrected_learner_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Counts the word the model corrected without printing the text."""
    run(tmp_path, GOOD_ANSWER.replace("gehen", "gehe"))

    printed = capsys.readouterr().out

    assert "L1_a task 1 performance 2: 1 words changed" in printed and "Haus" not in printed


@pytest.mark.parametrize(("answer", "expected"), [(GOOD_ANSWER, 0), ("sorry", 1)], ids=["usable", "unusable"])
def test_exit_code_reports_unusable_answers(tmp_path: Path, answer: str, expected: int) -> None:
    """Returns 1 only when the model's answer cannot be read."""
    code = run(tmp_path, answer)

    assert code == expected


@pytest.mark.parametrize(
    "answer",
    ["", "no json", '{"task": 1, "text": "a"}', '{"task": 1, "performance": 2, "text": " "}', '{"task": 1, "per'],
    ids=["empty", "prose", "missing-key", "blank-text", "cut-off"],
)
def test_parse_answer_rejects_unusable_answers(answer: str) -> None:
    """Returns None for an answer that is not the JSON asked for."""
    essay = parse_answer(answer, RULE_ESSAY)

    assert essay is None


def test_parse_answer_reads_fenced_json_with_raw_line_breaks() -> None:
    """Accepts a code fence and unescaped line breaks."""
    essay = parse_answer('```json\n{"task": 1, "performance": 2, "text": "a\nb"}\n```', RULE_ESSAY)

    assert essay is not None and essay.text == "a\nb"


@pytest.mark.parametrize(
    ("second", "expected"), [("ich\nhabe Zeit", 0), ("ich Zeit", 1), ("ich hatte viel Zeit", 2)],
    ids=["line-break-only", "dropped", "replaced-and-added"],
)
def test_changed_words_counts_edits(second: str, expected: int) -> None:
    """Counts edited words and ignores line breaks."""
    count = changed_words("ich habe Zeit", second)

    assert count == expected
