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

If the config has an [essays] table with [essays.synthetic.LEVEL] tables (keys: file,
heading; templates with {task} and {performance}; a heading may hold several lines
separated by \n), it also writes one one-page PDF per item and set, under
<out>/<essays.subdir>/<set_id>/, holding the heading lines and
about 100 random German words (with umlauts and sharp s).

If the config has a [tasks] table with [tasks.synthetic.LEVEL] tables (keys: header,
task_line with {task} and {minutes}, minutes: one per task), it also writes each
[[tasks.files]] sheet: the header lines, then per task its start line and about 40
random words.

If the config has a [documents] table, it also writes each [[documents.files]] entry
as a one-page PDF of DOCUMENT_WORDS random words; files of the same kind and level
get the same text, as reference documents reused across sets do.

Quirks a [[files]] entry may list: "zero_as_token" (writes the first zero token
instead of 0), "id_as_padded_text" (writes ids as text with spaces and
non-breaking spaces).

Usage:
    python scripts/make_synthetic.py --config private/config.toml --out private/synthetic --raters 30 --seed 1
"""

import argparse
import random
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path

from harmonise import Config, FileSpec, Item, load_config

SEVERITY_SD = 0.6
NOISE_SD = 0.7
FLAG_CUT = 0.8
FIRST_RATER_ID = 1000
ESSAY_WORDS = 100
TASK_WORDS = 40
DOCUMENT_WORDS = 300
WORDS_PER_LINE = 12
WORD_LIST = (
    "ich du wir ihr sie und aber weil dass sehr gern heute gestern morgen bald leider "
    "Liebe Grüße über schön Straße möchte Familie Freund Freundin Arbeit Stadt Wetter "
    "Zeit hoffentlich Wochenende Geburtstag Einladung Fußball Küche Bücher Österreich "
    "Ärger fährt läuft müssen können größer weiß Schüler Mädchen Frühstück"
).split()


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


def pdf_literal(text: str) -> bytes:
    """Encodes text as a PDF literal string in WinAnsi (cp1252) encoding."""
    raw = text.encode("cp1252")
    return b"(" + raw.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)") + b")"


def write_text_pdf(path: Path, lines: list[str]) -> None:
    """Writes a one-page PDF with a text layer holding the given lines."""
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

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
    page.replace_contents(stream)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        writer.write(fh)


def fake_essay(rng: random.Random, n_words: int = ESSAY_WORDS) -> list[str]:
    """Returns n_words random German words, broken into lines."""
    words = [rng.choice(WORD_LIST) for _ in range(n_words)]
    return [" ".join(words[i:i + WORDS_PER_LINE]) for i in range(0, len(words), WORDS_PER_LINE)]


def write_essays(config_path: Path, config: Config, out: Path, rng: random.Random) -> int:
    """Writes one synthetic essay PDF per item and set; returns how many it wrote."""
    essays = tomllib.loads(config_path.read_text(encoding="utf-8")).get("essays", {})
    templates = essays.get("synthetic", {})
    sets = sorted({(spec.set_id, spec.level) for spec in config.files})
    written = 0
    for set_id, level in sets:
        if level not in templates:
            continue
        keys = sorted({(i.task, i.performance) for i in config.code_items.values() if i.level == level})
        for task, performance in keys:
            names = {k: v.format(task=task, performance=performance) for k, v in templates[level].items()}
            write_text_pdf(out / essays["subdir"] / set_id / names["file"], [*names["heading"].split("\n"), *fake_essay(rng)])
            written += 1
    return written


def write_task_sheets(config_path: Path, config: Config, out: Path, rng: random.Random) -> int:
    """Writes one synthetic task sheet per [[tasks.files]] entry; returns how many it wrote."""
    tasks = tomllib.loads(config_path.read_text(encoding="utf-8")).get("tasks", {})
    templates = tasks.get("synthetic", {})
    levels = {spec.set_id: spec.level for spec in config.files}
    written = 0
    for entry in tasks.get("files", []):
        level = levels.get(entry["set_id"])
        if level not in templates:
            continue
        template = templates[level]
        lines = template["header"].split("\n")
        numbers = sorted({i.task for i in config.code_items.values() if i.level == level})
        for task, minutes in zip(numbers, template["minutes"], strict=True):
            lines += [template["task_line"].format(task=task, minutes=minutes), *fake_essay(rng, TASK_WORDS)]
        write_text_pdf(out / tasks["subdir"] / entry["set_id"] / entry["path"], lines)
        written += 1
    return written


def write_documents(config_path: Path, config: Config, out: Path) -> int:
    """Writes one synthetic PDF per [[documents.files]] entry; returns how many it wrote."""
    documents = tomllib.loads(config_path.read_text(encoding="utf-8")).get("documents", {})
    levels = {spec.set_id: spec.level for spec in config.files}
    for entry in documents.get("files", []):
        same_text = random.Random(f"{entry['kind']}-{levels.get(entry['set_id'], '')}")
        lines = fake_essay(same_text, DOCUMENT_WORDS)
        write_text_pdf(out / documents["subdir"] / entry["set_id"] / entry["path"], lines)
    return len(documents.get("files", []))


def main(argv: Sequence[str] | None = None) -> int:
    """Writes one synthetic workbook per configured file, and essay PDFs if configured."""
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
    essays = write_essays(args.config, config, args.out, rng)
    sheets = write_task_sheets(args.config, config, args.out, rng)
    documents = write_documents(args.config, config, args.out)
    print(f"Wrote {len(config.files)} synthetic workbooks, {essays} essay PDFs, {sheets} task sheets "
          f"and {documents} documents under {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
