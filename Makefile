# One-command builds. The data layout and data folder come from the private config.
CONFIG ?= private/config.toml

.PHONY: data synthetic test

data:       # every table from the real data, into outputs/ (run on the data server)
	uv run python scripts/build_data.py --config $(CONFIG) --out outputs

synthetic:  # synthetic data into private/synthetic and its tables into private/out
	uv run python scripts/build_data.py --config $(CONFIG) --synthetic private/synthetic --out private/out

test:
	uv run pytest -q
