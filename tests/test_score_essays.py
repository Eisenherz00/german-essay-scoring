"""Tests for german_essay_scoring.score_essays with a fake model on toy tables."""

import csv
from dataclasses import replace
from pathlib import Path

import pytest

from german_essay_scoring import score_essays
from german_essay_scoring.score_essays import (
    CONTEXTS,
    Case,
    examples_for,
    parse_bands,
    prompt_for,
    read_cases,
    read_humans,
)
from german_essay_scoring.tables import read_rows

GOOD_ANSWER = '{"alpha": "A", "beta": "B"}'
A_CASE = Case(key=("L1_a", 1, 1), level="L1", text="mein Text", task_prompt="die Aufgabe", rubric="die Kriterien",
              bands={"alpha": 4, "beta": 3})


def write_csv(path: Path, columns: str, rows: list[str]) -> None:
    """Writes a small CSV table."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows([columns.split(","), *(row.split(",") for row in rows)])


@pytest.fixture
def tables(tmp_path: Path) -> Path:
    """Writes the tables of one essay: alpha has an agreed reference, beta's differs between two years."""
    write_csv(tmp_path / "essays/essays.csv", "level,set_id,task,performance,text", ["L1,L1_a,1,1,Geheimtext"])
    write_csv(tmp_path / "tasks/tasks.csv", "set_id,task,text", ["L1_a,1,die Aufgabe"])
    write_csv(tmp_path / "documents/documents.csv", "kind,set_id,text", ["criteria,L1_a,die Kriterien"])
    write_csv(tmp_path / "harmonised/ratings.csv",
              "level,set_id,task,performance,criterion,attempt,is_reference,band",
              ["L1,L1_a,1,1,alpha,1,1,3", "L1,L1_a,1,1,alpha,1,1,3", "L1,L1_a,1,1,beta,1,1,3",
               "L1,L1_a,1,1,beta,1,1,0", "L1,L1_a,1,1,alpha,1,0,2", "L1,L1_a,1,1,alpha,2,0,4",
               "L1,L1_a,1,1,beta,1,0,2"])
    return tmp_path


def run(tables: Path, answer: str, *options: str) -> int:
    """Scores the toy essay with a model that always gives the same answer."""
    return score_essays.main(["--tables", str(tables), "--model", "org/m", "--out", str(tables / "scores"), *options],
                             lambda name: lambda prompt: answer)


def test_reference_the_years_dispute_is_left_empty(tables: Path) -> None:
    """Keeps the agreed reference and marks the disputed one as unknown."""
    humans = read_humans(tables / "harmonised/ratings.csv")

    assert humans.references == {("L1_a", 1, 1): {"alpha": 3, "beta": None}}


def test_human_raters_count_first_attempts_on_agreed_items(tables: Path) -> None:
    """Leaves out second attempts, the reference itself and disputed items."""
    humans = read_humans(tables / "harmonised/ratings.csv")

    assert humans.pairs == {("L1", "alpha"): {(2, 3): 1}, ("L1", "all criteria"): {(2, 3): 1}}


def test_scores_are_written_with_their_reference(tables: Path) -> None:
    """Writes one row per criterion and context, without a reference where it is disputed."""
    run(tables, GOOD_ANSWER)

    rows = read_rows(tables / "scores/org--m/scores.csv")

    expected = [("alpha", "4", "3"), ("beta", "3", "")] * len(CONTEXTS)
    assert [(r["criterion"], r["band"], r["reference"]) for r in rows] == expected


def test_run_of_one_context_keeps_the_scores_of_the_others(tables: Path) -> None:
    """Replaces the bands of the context that runs again, and no others."""
    run(tables, GOOD_ANSWER)

    run(tables, '{"alpha": "E", "beta": "E"}', "--context", "reasons")

    rows = read_rows(tables / "scores/org--m/scores.csv")
    assert [(r["context"], r["band"], r["reference"]) for r in rows if r["criterion"] == "alpha"] == [
        ("criteria", "4", "3"), ("rubric", "4", "3"), ("examples", "4", "3"), ("reasons", "0", "3")]


def test_answers_are_written_in_full(tables: Path) -> None:
    """Keeps the model's reasons next to its bands."""
    run(tables, f"a reason\n{GOOD_ANSWER}", "--context", "reasons")

    rows = read_rows(tables / "scores/org--m/answers.csv")

    assert [(r["context"], r["answer"]) for r in rows] == [("reasons", f"a reason\n{GOOD_ANSWER}")]


def test_summary_shows_agreement_without_the_essay(tables: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Prints the model's and the raters' agreement, and never the text."""
    run(tables, GOOD_ANSWER)

    printed = capsys.readouterr().out

    assert ("human raters: n 1;" in printed, "mean difference +1.00" in printed, "Geheimtext" in printed) == (
        True, True, False)


@pytest.mark.parametrize(("answer", "expected"), [(GOOD_ANSWER, 0), ("sorry", 1)], ids=["usable", "unusable"])
def test_exit_code_reports_unusable_answers(tables: Path, answer: str, expected: int) -> None:
    """Returns 1 when the model gave no bands."""
    code = run(tables, answer)

    assert code == expected


@pytest.mark.parametrize("table", ["tasks/tasks.csv", "documents/documents.csv"], ids=["task-prompt", "criteria"])
def test_essay_without_its_material_stops_the_run(tables: Path, table: str) -> None:
    """Raises instead of scoring an essay without its task or rating criteria."""
    write_csv(tables / table, "kind,set_id,task,text", ["criteria,another_set,1,x"])

    with pytest.raises(ValueError, match="has no task prompt"):
        read_cases(tables, read_humans(tables / "harmonised/ratings.csv"))


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("a reason with {braces}\n" + GOOD_ANSWER, {"alpha": 4, "beta": 3}),
     ('```json\n{"Alpha": " a ", "beta": "E"}\n```', {"alpha": 4, "beta": 0}), ('{"alpha": "A"}', None),
     ('{"alpha": "A", "beta": "F"}', None), ('{"alpha": "A", "beta": 3}', None),
     ('{"alpha": "A", "beta": ""}', None), ('{"alpha": "A", "beta": "AB"}', None), ("", None)],
    ids=["after-reasons", "fenced-and-untidy", "missing-criterion", "unknown-letter", "number", "empty-letter",
         "two-letters", "empty"],
)
def test_parse_bands_accepts_only_complete_answers(answer: str, expected: dict[str, int] | None) -> None:
    """Reads one band per criterion or rejects the whole answer."""
    bands = parse_bands(answer, ["alpha", "beta"])

    assert bands == expected


@pytest.mark.parametrize(
    ("context", "expected"), [("criteria", (False, False)), ("rubric", (True, False)), ("examples", (True, True)),
                            ("reasons", (True, True))],
)
def test_each_context_shows_more(context: str, expected: tuple[bool, bool]) -> None:
    """Adds the rating criteria, then rated examples."""
    other = replace(A_CASE, key=("L1_b", 1, 1), text="ein anderer Text")

    prompt = prompt_for(A_CASE, [A_CASE, other], context)

    assert ("die Kriterien" in prompt, "ein anderer Text" in prompt) == expected


@pytest.mark.parametrize(
    ("context", "expected"), [("examples", False), ("reasons", True)], ids=["bands-only", "reasons-first"],
)
def test_only_the_reasons_context_asks_for_reasons(context: str, expected: bool) -> None:
    """Asks for the evidence before the bands in one context alone."""
    prompt = prompt_for(A_CASE, [A_CASE], context)

    assert ("First write one short paragraph per criterion" in prompt) == expected


@pytest.mark.parametrize("context", list(CONTEXTS))
def test_prompt_never_shows_the_essays_own_rating(context: str) -> None:
    """Keeps the reference of the essay to rate out of its prompt."""
    prompt = prompt_for(A_CASE, [A_CASE], context)

    assert '"alpha": "A"' not in prompt


@pytest.mark.parametrize(
    "other",
    [replace(A_CASE, text="x"), replace(A_CASE, key=("L1_b", 2, 1), text="x"),
     replace(A_CASE, key=("L2_b", 1, 1), level="L2", text="x"), replace(A_CASE, key=("L1_b", 1, 1)),
     replace(A_CASE, key=("L1_b", 1, 1), text="x", bands={"alpha": 4, "beta": None})],
    ids=["same-set", "other-task", "other-level", "same-text", "disputed-reference"],
)
def test_unsuitable_essays_are_not_examples(other: Case) -> None:
    """Leaves out essays that would leak the rating or do not fit."""
    examples = examples_for(A_CASE, [A_CASE, other])

    assert examples == []


def test_examples_span_weak_to_strong() -> None:
    """Picks the weakest, a middling and the strongest of five essays."""
    others = [replace(A_CASE, key=("L1_b", 1, n), text=f"text {n}", bands={"alpha": n, "beta": n}) for n in range(5)]

    examples = examples_for(A_CASE, others)

    assert [text for text, _ in examples] == ["text 0", "text 2", "text 4"]
