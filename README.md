# Automated scoring of German L2 writing

Processes German learner texts and their ratings into tables. An open source language model, run
locally on the data server, separates each essay from the printed labels around it; fixed rules check
its answers and build the other tables.

**This repository contains code only, no data.** The project data are confidential and stay on the
data server. Never commit data, or model outputs that contain text.

## Usage

On the data server, with a GPU and the model downloaded:

```bash
make data
```

This writes ratings, essays, task prompts and reference documents to `outputs/`, and prints counts,
ids and file names only. The tables hold texts and ratings, so they stay on the server. Set another
model or GPU with `make data MODEL=<Hugging Face id> GPU=1`.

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
