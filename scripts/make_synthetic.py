"""Writes synthetic rating workbooks in the layout described by a harmonise config.

The workbooks have the configured files, sheets, column names, criterion codes or
texts, scales, fill colours and quirks, so that harmonise.py and later analysis code
can be developed without the real data. All values are random: never draw
conclusions from them.

Generative model: each item of a set gets one reference band (uniform on 0..4), shared
by all files of that set; in each file, each
rater r gets a severity s_r ~ Normal(0, SEVERITY_SD); a rating is
round(reference + s_r + Normal(0, NOISE_SD)) clipped to 0..4. Raters with
|s_r| > FLAG_CUT are coloured as too lenient or too strict. Each file also gets one
rater who appears twice and one rater who skips the last task.

Quirks a [[files]] entry may list: "zero_as_token" (writes the first zero token
instead of 0), "id_as_padded_text" (writes ids as text with spaces and
non-breaking spaces).

Usage:
    python scripts/make_synthetic.py --config private/config.toml --out private/synthetic --raters 30 --seed 1
"""

import argparse
import random
import sys
from collections.abc import Sequence
from pathlib import Path

from harmonise import Config, FileSpec, Item, load_config

SEVERITY_SD = 0.6
NOISE_SD = 0.7
FLAG_CUT = 0.8
FIRST_RATER_ID = 1000


def items_of(spec: FileSpec, config: Config) -> list[tuple[int, Item]]:
    """Returns (code, item) for every item of the file's level, in code order."""
    return sorted((code, item) for code, item in config.code_items.items() if item.level == spec.level)


def criterion_text(item: Item, config: Config) -> str:
    """Formats an item as criterion text with the config's text_template."""
    return config.text_template.format(level=item.level, task=item.task,
                                       performance=item.performance, criterion=item.criterion)


def fill_for(flag: str, config: Config) -> str | None:
    """Returns the ARGB colour the config maps to a flag name, if any."""
    return next((rgb for rgb, name in config.flags.items() if name == flag), None)


def format_id(rater_id: int, spec: FileSpec, rng: random.Random) -> object:
    """Writes an id as int, or as padded text when the file has the id_as_padded_text quirk."""
    if "id_as_padded_text" not in spec.quirks:
        return rater_id
    return rng.choice([f"{rater_id}", f" {rater_id}", f"{rater_id}\xa0\xa0"])


def format_score(value: float, spec: FileSpec, config: Config) -> object:
    """Writes a score, using the zero token for 0 when the file has the zero_as_token quirk."""
    if value == 0 and "zero_as_token" in spec.quirks and config.zero_tokens:
        return sorted(config.zero_tokens)[0]
    return int(value) if float(value).is_integer() else value


def rater_plan(n_raters: int, rng: random.Random) -> list[tuple[int, float, bool]]:
    """Returns (id, severity, skips_last_task) per rating session; one rater appears twice."""
    raters = [(FIRST_RATER_ID + i, rng.gauss(0, SEVERITY_SD), i == 1) for i in range(n_raters)]
    return [(0, 0.0, False), *raters, raters[0]]


def build_rows(spec: FileSpec, config: Config, n_raters: int, rng: random.Random,
               reference: dict[int, int]) -> list[tuple[list[object], str | None]]:
    """Returns the data rows of one workbook, each with the fill colour of its first cell.

    Args:
        spec: The file to build.
        config: The layout config.
        n_raters: Raters besides the reference.
        rng: The random generator.
        reference: Reference band per criterion code, shared by the files of one set.
    """
    items = items_of(spec, config)
    last_task = max(item.task for _, item in items)
    fields = list(spec.columns)
    rows = []
    for rater_id, severity, skips_last in rater_plan(n_raters, rng):
        flag = ("reference" if rater_id == 0 else "too_lenient" if severity > FLAG_CUT
                else "too_strict" if severity < -FLAG_CUT else "")
        fill = None if spec.fills == "none" or (flag == "reference" and spec.fills == "flags_only") \
            else fill_for(flag, config)
        country, centre = rng.randrange(1, 40), rng.randrange(1, 200)
        for code, item in items:
            if skips_last and item.task == last_task:
                continue
            noise = 0.0 if rater_id == 0 else rng.gauss(0, NOISE_SD)
            band = min(4, max(0, round(reference[code] + severity + noise)))
            scale = config.scales[config.scale_of[(item.level, item.task, item.criterion)]]
            values = {
                "rater_id": format_id(rater_id, spec, rng), "criterion_code": code,
                "criterion_text": criterion_text(item, config),
                "points": format_score(scale.points[band], spec, config),
                "file_code": format_score(scale.file_codes[band], spec, config),
                "country": country, "centre": centre,
            }
            rows.append(([values[f] for f in fields], fill))
    return rows


def write_workbook(path: Path, spec: FileSpec, rows: list[tuple[list[object], str | None]]) -> None:
    """Writes one workbook with the configured sheet name and header."""
    import openpyxl
    from openpyxl.styles import PatternFill

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = spec.sheet or "Sheet1"
    ws.append(list(spec.columns.values()))
    for values, fill in rows:
        ws.append(values)
        if fill:
            ws.cell(row=ws.max_row, column=1).fill = PatternFill("solid", fgColor=fill)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def main(argv: Sequence[str] | None = None) -> int:
    """Writes one synthetic workbook per configured file."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="root folder for the synthetic files")
    ap.add_argument("--raters", type=int, default=30, help="raters per file, besides the reference")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    config = load_config(args.config)
    rng = random.Random(args.seed)
    references: dict[str, dict[int, int]] = {}
    for spec in config.files:
        if spec.set_id not in references:
            references[spec.set_id] = {code: rng.randrange(5) for code, _ in items_of(spec, config)}
        rows = build_rows(spec, config, args.raters, rng, references[spec.set_id])
        write_workbook(args.out / spec.path, spec, rows)
    print(f"Wrote {len(config.files)} synthetic workbooks under {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
