# Automated scoring of German L2 writing

Code for building and evaluating automated essay scoring (AES) for German learner texts.

**This repository contains code only, no data.** The project data are confidential and stay on the
project's data server. Never commit data, model outputs that contain text, or notebook outputs.

## Contents

```
scripts/
  inventory.py    privacy-safe inventory and format probe of a data folder (no cell contents)
  harmonise.py    turns rating workbooks of several layouts into one long table (layout from a private config)
  make_synthetic.py  writes random workbooks (and essay PDFs) in the configured layout, for development
  extract_essays.py   extracts essay texts from one-essay-per-file PDFs into one table
  extract_tasks.py    splits task-sheet PDFs into one row per task prompt
  extract_documents.py  extracts the full text of reference documents, marking identical ones
  show_pdf.py     prints a PDF's text page by page, for a person to read on the server
  check_staged.py pre-commit hook: blocks commits that contain a term from a private denylist
  build_data.py   runs every step above in one go (see Makefile)
tests/            unit tests
```

## Quick start

Dependencies are pinned in `uv.lock` (Python 3.12, see `.python-version`).

```bash
uv sync                 # create .venv with the pinned dependencies
uv run pytest           # run the tests
```

On the data server:

```bash
uv run python scripts/inventory.py <data_dir> --out outputs/inventory
```

Without uv: `python3 -m venv .venv && .venv/bin/pip install openpyxl pytest`.

`inventory.py` prints a summary that contains no cell contents. File and folder names are pseudonymised
(`D01/F001.pdf`); the real names are only in `files.csv`, which stays on the server. Check the column
names before you share the summary; `--dump-max-rows` and `--docx-text` print real content of small
code-book sheets and .docx files. Run `python scripts/inventory.py --help` for the options.

## Private layout config

The data layout (file names, sheets, columns, codes, scales) is confidential, so it lives in
`private/config.toml`, which is gitignored; see `load_config` in `scripts/harmonise.py` for its keys.
Synthetic data built from it also stays in `private/`. The config's top-level `data_root` key names
the data folder on the server.

One command builds every table (ratings, essays, task prompts, reference documents):

```bash
make synthetic   # on a laptop: synthetic data in private/synthetic, tables in private/out
make data        # on the data server: tables from the real data in outputs/
```

(`make` runs `scripts/build_data.py`; without `make`, run that script with the arguments in the `Makefile`.)
Each step prints counts only. The tables hold texts and ratings, so on the server they stay in `outputs/`.

Install the denylist hook once per clone (the denylist itself is `private/denylist.txt`):

```bash
printf '#!/bin/sh\nexec .venv/bin/python scripts/check_staged.py\n' > .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
```

## Licence

Code: MIT (`LICENSE`).
