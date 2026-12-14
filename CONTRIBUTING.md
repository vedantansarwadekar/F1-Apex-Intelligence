# Contributing

## Ground rules
* No fabricated data, metrics or citations. Untrained = "unavailable".
* Keep real and synthetic datasets separate (`dataset` tag on every artefact).
* Features must only use information available at the prediction timestamp; add a leakage test for new
  features. Validation must be time-ordered.
* Label modelling assumptions in `configs/default.yaml` and the UI (`ASSUMPTION`).
* Every dashboard control must have a working callback; empty/untrained states explain what to run.

## Workflow
1. Create a venv (see INSTALLATION.md) and `pip install -e ".[dl,nlp,dev]"`.
2. Make changes in `src/apex`; add tests in `tests/` (use the session `synthetic` fixture - tests must not need
   the network or the real data directory).
3. Run `python -m pytest -m "not slow"`, `python -m ruff check src tests`, `python -m mypy`.
4. Update docs (ARCHITECTURE / METHODOLOGY / LIMITATIONS) and `TASKS.md`.

## Style
* Python 3.10+ type hints, docstrings on public functions, line length 110 (ruff).
* Pure functions in `analytics`/`features`; I/O only in ingestion, storage and model save/load.
* Charts: follow `apex/dashboard/theme.py` (validated palette, fixed categorical order, one axis per chart,
  status colours only for state).
