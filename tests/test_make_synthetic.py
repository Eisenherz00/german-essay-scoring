"""Tests for german_essay_scoring.make_synthetic on toy rating layouts."""

import random
import re

import pytest

from german_essay_scoring.config import FileSpec, Item, RatingLayout, Scale
from german_essay_scoring.make_synthetic import build_rows, rater_plan, reference_bands

A_SEED = 3
ITEMS = 70


def layout_with(bands: int) -> RatingLayout:
    """Returns a one-level layout of ITEMS items rated on a scale with the given number of bands."""
    scale = Scale(name="s", file_codes=tuple(float(b) for b in range(bands)),
                  points=tuple(float(10 * b) for b in range(bands)))
    items = {100 + p: Item(level="L1", task=1, performance=p, criterion="c") for p in range(ITEMS)}
    return RatingLayout(reference_id="0", zero_tokens=frozenset(), missing_tokens=frozenset(), flags={},
                        scales={"s": scale}, scale_of={("L1", 1, "c"): "s"}, code_items=items,
                        criteria={"L1": ("c",)}, text_pattern=re.compile("x"),
                        text_template="{task}", files=())


SPEC = FileSpec(path="a.xlsx", sheet=None, level="L1", year=2020, set_id="s", criterion_source="code",
                columns={"rater_id": "rater", "points": "points"}, quirks=(), fills="none")


@pytest.mark.parametrize("bands", [3, 7], ids=["three-bands", "seven-bands"])
def test_reference_bands_use_every_band_of_the_scale(bands: int) -> None:
    """Draws reference bands over exactly the bands of the item's scale."""
    drawn = reference_bands(SPEC, layout_with(bands), random.Random(A_SEED))

    assert set(drawn.values()) == set(range(bands))


@pytest.mark.parametrize("bands", [3, 7], ids=["three-bands", "seven-bands"])
def test_written_points_stay_on_the_scale(bands: int) -> None:
    """Writes only points of the scale, whatever its number of bands."""
    layout = layout_with(bands)
    rng = random.Random(A_SEED)

    rows = build_rows(SPEC, layout, 5, rng, reference_bands(SPEC, layout, rng))

    assert {values[1] for values, _ in rows} <= {int(p) for p in layout.scales["s"].points}


def test_rater_plan_needs_two_raters() -> None:
    """Rejects a plan with fewer raters than the repeated and the partial rater need."""
    with pytest.raises(ValueError, match="at least 2"):
        rater_plan(1, random.Random(A_SEED))
