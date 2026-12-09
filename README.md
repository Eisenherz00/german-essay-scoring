# Automated scoring of German L2 writing

Code for building and evaluating automated essay scoring (AES) for German learner texts.

**This repository contains code only, no data.** The project data are confidential and stay on the
project's data server. Never commit data, model outputs that contain text, or notebook outputs.

## Contents

```
scripts/
  inventory.py    privacy-safe inventory of a data folder (structure and counts only, no cell contents)
tests/            unit tests
```

## Quick start

```bash
python -m unittest discover -s tests
```

On the data server:

```bash
python scripts/inventory.py <data_dir> --out outputs/inventory
```

`inventory.py` prints a summary that contains no cell contents. File names are printed as they are,
so check them before you share the output. Run `python scripts/inventory.py --help` for the options.

## Licence

Code: MIT (`LICENSE`).
