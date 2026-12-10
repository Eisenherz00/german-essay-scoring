# One-command data processing, scoring and checks. The data layout and data folder come from the private config.
CONFIG ?= private/config.toml
MODEL ?= Qwen/Qwen3.8-27B
GPU ?= 0,1
GPU_RUN = HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$(GPU) uv run --with torch --with transformers --with accelerate python

.PHONY: data score baseline calibrate analyse check hook

data:   # every table from the real data, into outputs/ (data server; needs GPUs and the downloaded MODEL)
	$(GPU_RUN) -m german_essay_scoring.build_data --config $(CONFIG) --model $(MODEL) --out outputs

score:  # the MODEL's bands for every essay, and their agreement with the reference (after make data)
	$(GPU_RUN) -m german_essay_scoring.score_essays --model $(MODEL) --tables outputs --out outputs/scores $(if $(CONTEXT),--context $(CONTEXT))

baseline:  # the same comparison for a traditional method, without a language model (after make data)
	uv run python -m german_essay_scoring.baseline --tables outputs --out outputs/scores

calibrate:  # corrects the MODEL's bands with the help of the other essays (after make score)
	uv run python -m german_essay_scoring.calibrate --model $(MODEL) --tables outputs --scores outputs/scores

analyse:  # the MODEL among the human raters, its worst errors, and the essays needed (after make score)
	uv run python -m german_essay_scoring.analyse --model $(MODEL) --tables outputs --scores outputs/scores

check:  # lint, type check and tests; run before every commit
	uv run ruff check .
	uv run mypy
	uv run pytest -q

hook:   # installs the pre-commit hook that blocks data files and denylisted terms
	printf '#!/bin/sh\nexec .venv/bin/python -m german_essay_scoring.check_staged\n' > .git/hooks/pre-commit
	chmod +x .git/hooks/pre-commit
