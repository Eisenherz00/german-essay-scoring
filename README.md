# Automated scoring of German L2 writing

Code for building and evaluating automated essay scoring (AES) for German learner texts.

**This repository contains code only, no data.** The project data are confidential and stay on the
project's data server. Never commit data, model outputs that contain text, or notebook outputs.

## Contents

```
german_essay_scoring/
  inventory.py          privacy-safe inventory and format probe of a data folder (no cell contents)
  config.py             reads the private layout config (one parser for every step)
  harmonise.py          turns rating workbooks of several layouts into one long table
  make_synthetic.py     writes random workbooks and PDFs in the configured layout, for development
  extract_essays.py     extracts essay texts from one-essay-per-file PDFs into one table
  extract_tasks.py      splits task-sheet PDFs into one row per task prompt
  extract_documents.py  extracts the full text of reference documents, marking identical ones
  qwen_extract.py       extracts the essays with a local language model, as a comparison (`make qwen`)
  build_data.py         runs the build steps above in one go (see Makefile)
  check_data.py         checks the built tables for extraction and linking mistakes
  show_pdf.py           prints a PDF's text page by page, for a person to read on the server
  check_staged.py       pre-commit hook: blocks data files and terms from a private denylist
  pdf.py, tables.py     shared PDF reading and CSV helpers
tests/                  unit tests
```

Run every module from the repository root as `uv run python -m german_essay_scoring.<module>`;
`--help` lists its options.

## Quick start

Dependencies are pinned in `uv.lock` (Python 3.12, see `.python-version`).

```bash
uv sync                 # create .venv with the pinned dependencies and dev tools
make check              # ruff, mypy and the tests; run before every commit
```

On the data server:

```bash
uv run python -m german_essay_scoring.inventory <data_dir> --out outputs/inventory
```

Without uv: `python3 -m venv .venv && .venv/bin/pip install openpyxl pypdf pytest`, then run the
modules with `.venv/bin/python -m`.

`inventory.py` prints a summary that contains no cell contents. File and folder names are pseudonymised
(`D01/F001.pdf`); the real names are only in `files.csv`, which stays on the server. Check the column
names before you share the summary; `--dump-max-rows` and `--docx-text` print real content of small
code-book sheets and .docx files.

## Private layout config

The data layout (file names, sheets, columns, codes, scales) is confidential, so it lives in
`private/config.toml`, which is gitignored; see `german_essay_scoring/config.py` for its keys.
Synthetic data built from it also stays in `private/`. The config's top-level `data_root` key names
the data folder on the server.

One command builds every table (ratings, essays, task prompts, reference documents):

```bash
make synthetic   # on a laptop: synthetic data in private/synthetic, tables in private/out
make data        # on the data server: tables from the real data in outputs/
```

(Without `make`, run the commands in the `Makefile`.) Each step prints counts only. The tables hold
texts and ratings, so on the server they stay in `outputs/`.

Check the built tables for extraction and linking mistakes (counts and item ids only):

```bash
make check-synthetic   # on a laptop, after make synthetic
make check-data        # on the data server, after make data
```

Install the pre-commit hook once per clone with `make hook`. It blocks staged data files (.csv, .xlsx,
.pdf, ...) and any term from the denylist `private/denylist.txt`, whatever its case or umlaut spelling.

## Licence

Code: MIT (`LICENSE`).
