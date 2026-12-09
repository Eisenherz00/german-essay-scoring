"""Writes synthetic data files in the layout described by the private config.

The rating workbooks have the configured files, sheets, column names, criterion codes
or texts, scales, fill colours and quirks, so that the build steps and later analysis
code can be developed without the real data. All values are random: never draw
conclusions from them.

Generative model: each item of a set gets one reference band (uniform over the bands of
its scale), shared by all files of that set; in each file, each rater r gets a severity
s_r ~ Normal(0, SEVERITY_SD); a rating is round(reference + s_r + Normal(0, NOISE_SD))
clipped to the scale's bands. Raters with |s_r| > FLAG_CUT are coloured as too lenient
or too strict. Each file also gets one rater who appears twice and one rater who skips
the last task.

With [essays.synthetic.LEVEL] tables it also writes one one-page PDF per item and set,
under <out>/<essays.subdir>/<set_id>/, holding the heading lines and ESSAY_WORDS random
German words (with umlauts and sharp s).

With [tasks.synthetic.LEVEL] tables it also writes each [[tasks.files]] sheet: the
header lines, then per task its start line and TASK_WORDS random words.

With a [documents] table it also writes each [[documents.files]] entry as a one-page
PDF of DOCUMENT_WORDS random words; files of the same kind and level get the same text,
as reference documents reused across sets do.

Quirks a [[files]] entry may list: "zero_as_token" (writes the first zero token
instead of 0), "id_as_padded_text" (writes ids as text with spaces and
non-breaking spaces).

Usage:
    python -m german_essay_scoring.make_synthetic --config private/config.toml --out private/synthetic \\
        --raters 30 --seed 1
"""

import argparse
import random
import sys
from collections.abc import Sequence
from pathlib import Path

from german_essay_scoring.config import (
    Config,
    DocumentLayout,
    EssayLayout,
    FileSpec,
    Item,
    RatingLayout,
    TaskLayout,
    load_config,
    require,
)

SEVERITY_SD = 0.6
NOISE_SD = 0.7
FLAG_CUT = 0.8
FIRST_RATER_ID = 1000
MIN_RATERS = 2  # one rater appears twice, another skips the last task
ESSAY_WORDS = 100
TASK_WORDS = 40
DOCUMENT_WORDS = 300
WORDS_PER_LINE = 12
WORD_LIST = (
    "ich", "du", "wir", "ihr", "sie", "und", "aber", "weil", "dass", "sehr", "gern", "heute", "gestern",
    "morgen", "bald", "leider", "Liebe", "Grüße", "über", "schön", "Straße", "möchte", "Familie", "Freund",
    "Freundin", "Arbeit", "Stadt", "Wetter", "Zeit", "hoffentlich", "Wochenende", "Geburtstag", "Einladung",
    "Fußball", "Küche", "Bücher", "Österreich", "Ärger", "fährt", "läuft", "müssen", "können", "größer",
    "weiß", "Schüler", "Mädchen", "Frühstück",
)

type Row = tuple[list[object], str | None]  # cell values, fill colour of the first cell


def items_of(spec: FileSpec, layout: RatingLayout) -> list[tuple[int, Item]]:
    """Returns (code, item) for every item of the file's level, in code order."""
    return sorted((code, item) for code, item in layout.code_items.items() if item.level == spec.level)


def reference_bands(spec: FileSpec, layout: RatingLayout, rng: random.Random) -> dict[int, int]:
    """Returns a reference band per criterion code, drawn uniformly over the bands of the item's scale."""
    return {code: rng.randrange(len(layout.scale_for(item).points)) for code, item in items_of(spec, layout)}


def criterion_text(item: Item, layout: RatingLayout) -> str:
    """Formats an item as criterion text with the layout's text_template."""
    return layout.text_template.format(level=item.level, task=item.task,
                                       performance=item.performance, criterion=item.criterion)


def fill_for(flag: str, layout: RatingLayout) -> str | None:
    """Returns the ARGB colour the layout maps to a flag name, if any."""
    return next((rgb for rgb, name in layout.flags.items() if name == flag), None)


def format_id(rater_id: int, spec: FileSpec, rng: random.Random) -> object:
    """Writes an id as int, or as padded text when the file has the id_as_padded_text quirk."""
    if "id_as_padded_text" not in spec.quirks:
        return rater_id
    return rng.choice([f"{rater_id}", f" {rater_id}", f"{rater_id}\xa0\xa0"])


def format_score(value: float, spec: FileSpec, layout: RatingLayout) -> object:
    """Writes a score, using the zero token for 0 when the file has the zero_as_token quirk."""
    if value == 0 and "zero_as_token" in spec.quirks and layout.zero_tokens:
        return min(layout.zero_tokens)
    return int(value) if float(value).is_integer() else value


def rater_plan(n_raters: int, rng: random.Random) -> list[tuple[int, float, bool]]:
    """Returns (id, severity, skips_last_task) per rating session; one rater appears twice.

    Raises:
        ValueError: If n_raters is below MIN_RATERS.
    """
    if n_raters < MIN_RATERS:
        raise ValueError(f"need at least {MIN_RATERS} raters, got {n_raters}")
    raters = [(FIRST_RATER_ID + i, rng.gauss(0, SEVERITY_SD), i == 1) for i in range(n_raters)]
    return [(0, 0.0, False), *raters, raters[0]]


def build_rows(spec: FileSpec, layout: RatingLayout, n_raters: int, rng: random.Random,
               reference: dict[int, int]) -> list[Row]:
    """Returns the data rows of one workbook, each with the fill colour of its first cell.

    Args:
        spec: The file to build.
        layout: The rating layout.
        n_raters: Raters besides the reference.
        rng: The random generator.
        reference: Reference band per criterion code, shared by the files of one set.
    """
    items = items_of(spec, layout)
    last_task = max(item.task for _, item in items)
    fields = list(spec.columns)
    rows = []
    for rater_id, severity, skips_last in rater_plan(n_raters, rng):
        flag = ("reference" if rater_id == 0 else "too_lenient" if severity > FLAG_CUT
                else "too_strict" if severity < -FLAG_CUT else "")
        no_fill = spec.fills == "none" or (flag == "reference" and spec.fills == "flags_only")
        fill = None if no_fill else fill_for(flag, layout)
        country, centre = rng.randrange(1, 40), rng.randrange(1, 200)
        for code, item in items:
            if skips_last and item.task == last_task:
                continue
            noise = 0.0 if rater_id == 0 else rng.gauss(0, NOISE_SD)
            scale = layout.scale_for(item)
            band = min(len(scale.points) - 1, max(0, round(reference[code] + severity + noise)))
            values = {
                "rater_id": format_id(rater_id, spec, rng), "criterion_code": code,
                "criterion_text": criterion_text(item, layout),
                "points": format_score(scale.points[band], spec, layout),
                "file_code": format_score(scale.file_codes[band], spec, layout),
                "country": country, "centre": centre,
            }
            rows.append(([values[f] for f in fields], fill))
    return rows


def write_workbook(path: Path, spec: FileSpec, rows: list[Row]) -> None:
    """Writes one workbook with the configured sheet name and header."""
    import openpyxl
    from openpyxl.styles import PatternFill

    wb = openpyxl.Workbook()
    ws = wb.worksheets[0]
    ws.title = spec.sheet or "Sheet1"
    ws.append(list(spec.columns.values()))
    for values, fill in rows:
        ws.append(values)
        if fill:
            ws.cell(row=ws.max_row, column=1).fill = PatternFill("solid", fgColor=fill)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def pdf_literal(text: str) -> bytes:
    """Encodes text as a PDF literal string in WinAnsi (cp1252) encoding."""
    raw = text.encode("cp1252")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def write_text_pdf(path: Path, lines: list[str]) -> None:
    """Writes a one-page PDF with a text layer holding the given lines."""
    from pypdf import PdfWriter
    from pypdf.generic import ContentStream, DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page = writer.add_blank_page(width=595, height=842)
    font = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
        NameObject("/Encoding"): NameObject("/WinAnsiEncoding"),
    })
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
    body = b" T* ".join(pdf_literal(line) + b" Tj" for line in lines)
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 11 Tf 15 TL 60 780 Td " + body + b" ET")
    page.replace_contents(ContentStream(stream, writer))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        writer.write(fh)


def fake_essay(rng: random.Random, n_words: int = ESSAY_WORDS) -> list[str]:
    """Returns n_words random German words, broken into lines."""
    words = [rng.choice(WORD_LIST) for _ in range(n_words)]
    return [" ".join(words[i:i + WORDS_PER_LINE]) for i in range(0, len(words), WORDS_PER_LINE)]


def write_essays(essays: EssayLayout, ratings: RatingLayout, out: Path, rng: random.Random) -> int:
    """Writes one synthetic essay PDF per item and set; returns how many it wrote."""
    sets = sorted({(spec.set_id, spec.level) for spec in ratings.files})
    written = 0
    for set_id, level in sets:
        template = essays.synthetic.get(level)
        if template is None:
            continue
        keys = sorted({(i.task, i.performance) for i in ratings.code_items.values() if i.level == level})
        for task, performance in keys:
            name = template.file.format(task=task, performance=performance)
            heading = template.heading.format(task=task, performance=performance).split("\n")
            write_text_pdf(out / essays.subdir / set_id / name, [*heading, *fake_essay(rng)])
            written += 1
    return written


def write_task_sheets(tasks: TaskLayout, ratings: RatingLayout, out: Path, rng: random.Random) -> int:
    """Writes one synthetic task sheet per [[tasks.files]] entry of a rated set; returns how many it wrote."""
    rated_sets = {spec.set_id for spec in ratings.files}
    written = 0
    for sheet in tasks.sheets:
        template = tasks.synthetic.get(sheet.level)
        if template is None or sheet.set_id not in rated_sets:
            continue
        lines = template.header.split("\n")
        numbers = sorted({i.task for i in ratings.code_items.values() if i.level == sheet.level})
        for task, minutes in zip(numbers, template.minutes, strict=True):
            lines += [template.task_line.format(task=task, minutes=minutes), *fake_essay(rng, TASK_WORDS)]
        write_text_pdf(out / tasks.subdir / sheet.set_id / sheet.path, lines)
        written += 1
    return written


def write_documents(documents: DocumentLayout, ratings: RatingLayout, out: Path) -> int:
    """Writes one synthetic PDF per [[documents.files]] entry; returns how many it wrote."""
    levels = {spec.set_id: spec.level for spec in ratings.files}
    for entry in documents.files:
        same_text = random.Random(f"{entry.kind}-{levels.get(entry.set_id, '')}")
        write_text_pdf(out / documents.subdir / entry.set_id / entry.path, fake_essay(same_text, DOCUMENT_WORDS))
    return len(documents.files)


def write_all(config: Config, out: Path, *, n_raters: int, seed: int) -> str:
    """Writes every synthetic file the config describes; returns a one-line count."""
    ratings = require(config.ratings, "[[files]] tables")
    rng = random.Random(seed)
    references: dict[str, dict[int, int]] = {}
    for spec in ratings.files:
        if spec.set_id not in references:
            references[spec.set_id] = reference_bands(spec, ratings, rng)
        write_workbook(out / spec.path, spec, build_rows(spec, ratings, n_raters, rng, references[spec.set_id]))
    essays = write_essays(config.essays, ratings, out, rng) if config.essays else 0
    sheets = write_task_sheets(config.tasks, ratings, out, rng) if config.tasks else 0
    documents = write_documents(config.documents, ratings, out) if config.documents else 0
    return (f"Wrote {len(ratings.files)} synthetic workbooks, {essays} essay PDFs, {sheets} task sheets "
            f"and {documents} documents under {out}/")


def main(argv: Sequence[str] | None = None) -> int:
    """Writes one synthetic workbook per configured file, and essay, task and document PDFs if configured."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="root folder for the synthetic files")
    ap.add_argument("--raters", type=int, default=30, help=f"raters per file besides the reference (>= {MIN_RATERS})")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    if args.raters < MIN_RATERS:
        ap.error(f"--raters must be at least {MIN_RATERS}")
    print(write_all(load_config(args.config), args.out, n_raters=args.raters, seed=args.seed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
