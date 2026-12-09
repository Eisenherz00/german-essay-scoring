# Automated scoring of German L2 writing

Code for building and evaluating automated essay scoring (AES) for German learner texts.

**This repository contains code only, no data.** The project data are confidential and stay on the
project's data server. Never commit data, model outputs that contain text, or notebook outputs.

## Contents

```
scripts/
  inventory.py    privacy-safe inventory and format probe of a data folder (no cell contents)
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

## Licence

Code: MIT (`LICENSE`).
