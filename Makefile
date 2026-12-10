# One-command builds and checks. The data layout and data folder come from the private config.
CONFIG ?= private/config.toml
GPU ?= 0
RUN = uv run python -m german_essay_scoring

.PHONY: data synthetic check-data check-synthetic qwen check test hook

data:             # every table from the real data, into outputs/ (run on the data server)
	$(RUN).build_data --config $(CONFIG) --out outputs

synthetic:        # synthetic data into private/synthetic and its tables into private/out
	$(RUN).build_data --config $(CONFIG) --synthetic private/synthetic --out private/out

check-data:       # checks of the tables in outputs/ (run on the data server, after make data)
	$(RUN).check_data --config $(CONFIG) --tables outputs

check-synthetic:  # the same checks on the synthetic tables (after make synthetic)
	$(RUN).check_data --config $(CONFIG) --tables private/out --root private/synthetic

qwen:             # essays extracted by the local model, into outputs/qwen_essays (data server, needs a GPU)
	HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$(GPU) uv run --with torch --with transformers \
		python -m german_essay_scoring.qwen_extract --config $(CONFIG) --out outputs/qwen_essays

check:            # lint, type check and tests; run before every commit
	uv run ruff check .
	uv run mypy
	uv run pytest -q

test:
	uv run pytest -q

hook:             # installs the pre-commit hook that blocks data files and denylisted terms
	printf '#!/bin/sh\nexec .venv/bin/python -m german_essay_scoring.check_staged\n' > .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit
