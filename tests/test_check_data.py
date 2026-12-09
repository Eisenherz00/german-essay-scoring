"""Tests for scripts/check_data.py on small hand-made tables."""

import pytest

import check_data

PROMPTS = ["Please describe the garden party", "Please describe the railway station"]


def essay(text: str, performance: str = "1", words: str = "10") -> dict[str, str]:
    """Returns an essay row of task 1."""
    return {"level": "L1", "set_id": "s", "task": "1", "performance": performance, "words": words, "text": text}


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
