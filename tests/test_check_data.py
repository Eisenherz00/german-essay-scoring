"""Tests for german_essay_scoring.check_data on small hand-made tables."""

import re
from pathlib import Path

import pytest

from german_essay_scoring import check_data
from german_essay_scoring.config import EssayLayout
from german_essay_scoring.make_synthetic import write_text_pdf

PROMPTS = ["Please describe the garden party", "Please describe the railway station"]


def essay(text: str, performance: str = "1", words: str = "10", source_file: str = "") -> dict[str, str]:
    """Returns an essay row of task 1."""
    return {"level": "L1", "set_id": "s", "task": "1", "performance": performance, "words": words, "text": text,
            "source_file": source_file}


def rating(performance: str, band: str, *, year: str = "2020", reference: str = "0") -> dict[str, str]:
    """Returns a rating row of task 1."""
    return {"set_id": "s", "year": year, "task": "1", "performance": performance, "criterion": "c",
            "band": band, "points": band, "is_reference": reference}


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Our garden was lovely", [PROMPTS[0]]), ("The railway was late", [PROMPTS[1]]),
     ("Please describe", PROMPTS)],
    ids=["first-prompt", "second-prompt", "only-shared-words"],
)
def test_best_prompts_ignores_words_every_prompt_holds(text: str, expected: list[str]) -> None:
    """Picks the prompt by its telling words and returns all prompts on a tie."""
    best = check_data.best_prompts(text, PROMPTS)

    assert best == expected


def test_essay_on_another_prompt_is_listed() -> None:
    """Names the essay that is closer to another task's prompt."""
    tasks = [{"level": "L1", "set_id": "s", "task": str(i), "text": p} for i, p in enumerate(PROMPTS, start=1)]

    lines = check_data.task_lines([essay("The railway was late")], tasks)

    assert "- closer to another prompt: 1 (s/1.1)" in lines


def test_reversed_reference_gives_a_negative_correlation() -> None:
    """Shows a year whose reference runs against its raters."""
    raters = [rating("1", "0"), rating("2", "2"), rating("3", "4")]
    reference = [rating("1", "4", reference="1"), rating("2", "2", reference="1"), rating("3", "0", reference="1")]

    lines = check_data.rating_lines(raters + reference)

    assert lines == ["- s 2020: raters vs reference -1.00; raters vs other years: none"]


def test_pairing_counts_pairs_where_the_longer_essay_scores_higher() -> None:
    """Counts agreeing pairs among the essays of one task."""
    essays = [essay("", "1", "10"), essay("", "2", "20"), essay("", "3", "30")]

    line = check_data.pairing_line(essays, [rating("1", "1"), rating("2", "3"), rating("3", "2")])

    assert line.startswith("- the longer essay has more points in 2 of 3 pairs")


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [("ab c", "a\nbc", True), ("ab", "ba", False)],
    ids=["whitespace-only", "reordered"],
)
def test_same_letters_in_order(left: str, right: str, expected: bool) -> None:
    """Ignores whitespace and notices a changed order."""
    same = check_data.same_letters_in_order(left, right)

    assert same is expected


def test_swapped_reference_essays_fit_better_in_the_other_order() -> None:
    """Finds the order that undoes a swap of two essays in the reference."""
    raters = [rating("1", "0"), rating("2", "4")]
    reference = [rating("1", "4", reference="1"), rating("2", "0", reference="1")]

    lines = check_data.order_lines(raters + reference)

    assert "mean distance as given 4.00, best 0.00 with order 2,1" in lines[0]


def test_reading_difference_counts_letters_in_only_one_reading() -> None:
    """Counts the letters that each reading has alone."""
    difference = check_data.reading_difference("a b c", "a b x y")

    assert difference.startswith("letters 3, only in stored order 1, only in page order 2")


@pytest.mark.parametrize(
    ("text", "expected"),
    [("Grüße aus Köln - bis bald", False), ("Gr\ufffd\ufffde", True), ("(cid:12)", True), ("a\ue000b", True),
     ("a\x01b", True)],
    ids=["clean-with-hyphen", "replacement-char", "cid-marker", "private-use", "control-char"],
)
def test_has_broken_characters_flags_extraction_failures(text: str, expected: bool) -> None:
    """Flags replacement, cid, private-use and control characters, not umlauts or hyphens."""
    broken = check_data.has_broken_characters(text)

    assert broken is expected


def test_candidate_orders_tries_every_order_of_few_essays() -> None:
    """Returns all 6 orders of 3 essays, the given order first."""
    orders = check_data.candidate_orders(["1", "2", "3"])

    assert (len(orders), orders[0]) == (6, ("1", "2", "3"))


def test_candidate_orders_tries_only_swaps_of_many_essays() -> None:
    """Returns the given order and the 45 swaps of 10 essays instead of 10! orders."""
    numbers = [str(n) for n in range(1, 11)]

    orders = check_data.candidate_orders(numbers)

    assert (len(orders), orders[0], ("2", "1", *numbers[2:]) in orders) == (46, tuple(numbers), True)


def test_order_lines_sorts_essay_numbers_numerically() -> None:
    """Reports the best order with essay 10 after essay 2."""
    numbers = [str(n) for n in range(1, 11)]
    ratings = ([rating(n, "1") for n in numbers]
               + [rating(n, "1", reference="1") for n in numbers])

    lines = check_data.order_lines(ratings)

    assert "with order 1,2,3,4,5,6,7,8,9,10;" in lines[0]


@pytest.mark.parametrize(
    ("stored", "expected"),
    [("eins zwei\ndrei", "- reading differs between stored and page order: 0"),
     ("drei eins zwei", "- reading differs between stored and page order: 1")],
    ids=["same-reading", "reordered"],
)
def test_text_lines_compares_stored_and_page_order(tmp_path: Path, stored: str, expected: str) -> None:
    """Counts an essay whose stored text reads differently from its PDF in page order."""
    write_text_pdf(tmp_path / "essays" / "s" / "e.pdf", ["eins zwei", "drei"])
    layout = EssayLayout(subdir="essays", file_pattern=re.compile("x"), heading_pattern=re.compile("^Heading$"),
                         level_pattern=re.compile("x"), synthetic={})

    lines = check_data.text_lines([essay(stored, source_file="s/e.pdf")], tmp_path, layout)

    assert expected in lines


def test_sections_whose_tables_are_missing_are_skipped(tmp_path: Path) -> None:
    """Runs the rating checks and skips every check that needs the missing essays or tasks table."""
    sections = check_data.check_sections(None, None, [rating("1", "1")], tmp_path, None)

    assert (sections["essay text"], sections["essays vs task prompts"], sections["essays vs ratings"]) == (
        ["- skipped: no essays table"], ["- skipped: no essays or tasks table"],
        ["- skipped: no essays or ratings table"])
