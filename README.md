# Automated scoring of German L2 writing

Processes German learner texts and their ratings into tables, and scores the texts with an open source
language model run locally on the data server. Fixed rules build the tables; the model also names the
printed labels around each essay, which is reported as a comparison with the rules.

**This repository contains code only, no data.** The project data are confidential and stay on the
data server. Never commit data, or model outputs that contain text.

## Usage

On the data server, with two GPUs and the model downloaded:

```bash
make data       # builds the tables
make score      # scores the essays and compares the bands with the reference and the human raters
make baseline   # does the same with a traditional method, as a yardstick
make calibrate  # corrects the model's bands for being too strict or lenient
make analyse    # places the model among the human raters and lists its errors
```

`make data` writes ratings, essays, task prompts and reference documents to `outputs/`. All
commands print counts, ids, file names and agreement figures only; the tables hold texts and ratings, so
they stay on the server. Set another model or GPU with
`make score MODEL=<Hugging Face id> GPU=0`. `make score CONTEXT=reasons` runs a single context, here the
one in which the model gives its reasons before its bands, and keeps the scores of the others.

The data layout is confidential and lives in the gitignored `private/config.toml`; see
`german_essay_scoring/config.py` for its keys.

## Development

```bash
uv sync      # the pinned dependencies and dev tools (Python 3.12)
make check   # ruff, mypy and the tests
make hook    # pre-commit hook that blocks data files and terms from private/denylist.txt
```

## Licence

Code: MIT (`LICENSE`).
