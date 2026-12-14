# CLAUDE.md - permanent project instructions

Project: **F1 Apex Intelligence - AI-Powered Race Analytics & Strategy Platform**.
Local-first Python platform (Dash + Plotly UI) for F1 analytics, ML, simulation, NLP and RAG.

## Environment
- Windows 11, PowerShell 5.1. Python **3.11** virtualenv at `.venv` (`.\.venv\Scripts\python.exe`).
- CPU only (MX230 2 GB is not used for DL). 7.8 GB RAM -> keep models small, load lazily.
- Package source lives in `src/apex`, installed editable (`pip install -e .`).
- Run the app: `.\.venv\Scripts\python.exe -m apex` (dashboard on http://127.0.0.1:8050).
- CLI: `python -m apex --help` (serve, demo, ingest, train, rag, status, validate).

## Non-negotiable rules
1. Never fabricate data, metrics, results or citations. Untrained model => "unavailable" in UI.
2. Synthetic demo data (fictional drivers/teams/circuits, seasons 2091+) is stored under
   `data/processed/synthetic` and must never be mixed into real-data training. Every artefact carries
   a `dataset` tag (`real` | `synthetic`).
3. No data leakage: features for a prediction use only information available at its timestamp.
   Race features are computed from races strictly before the target race (`shift`/expanding windows).
   Validation is chronological (season-based / race-based), never random lap splits.
4. Numerical answers of the AI Race Engineer come from Python tools, never from the LLM.
5. Every dashboard control must do something; empty/untrained states must explain what to run.
6. Modelling assumptions (fuel effect, pit loss fallback, SC factors) live in `configs/default.yaml`
   and are labelled ASSUMPTION in UI and docs.
7. Measured telemetry channels vs derived quantities must be labelled distinctly.
8. Do not claim optimality outside the explicitly defined simulator; RL must be compared to baselines.
9. Imagery: only locally cached Wikimedia **Commons** portraits (with attribution) or monogram fallbacks; no team
   logos or official F1 imagery. Team colours are approximate accents from `configs/themes.yaml`, contrast-corrected.
10. Titles / "final" standings only for complete seasons; in-progress standings are labelled provisional.

## Layout
- `src/apex/config` settings loader; `utils` logging/http/paths
- `src/apex/data` ingestion (jolpica, fastf1, openf1, radio), processing, validation, storage (parquet+duckdb,
  sqlite metadata), synthetic demo generator, `catalog.py` unified data access
- `src/apex/features`, `analytics`, `models/*`, `strategy`, `simulation`, `nlp`, `rag`, `agents`
- `src/apex/dashboard` command-center UI: `shell.py` (page registry, header slicers, sidebar), `app.py` (router,
  global state `apex-state`, focus/drill-through/search/reset, theme engine callback), `theme.py` (tokens + Plotly
  template), `themes.py` (team theme registry, contrast, circuit watermark), `components.py`, `figures.py`,
  `pages/*.py` (each exposes `layout(state)` + callbacks), `assets/apex.css`. Pages never write JavaScript.
- Analytics for profiles: `src/apex/analytics/profiles.py` (driver career, constructor history, circuit profile).
- `tests/` pytest (unit / integration / data / models / simulation). Tests use the synthetic dataset
  generated into a temp dir so they never need network access.

## Data sources (as of 2026-11)
- Jolpica (results) + **OpenF1 (laps/telemetry/race control/radio list, default)** + MultiViewer (circuits).
- FastF1 / F1 live-timing returns HTTP 401 without an F1 account -> optional only.
- Long downloads/trainings: launch with `Start-Process` (tool background jobs time out after 10 minutes).

## Workflow
- After each change: `.\.venv\Scripts\python.exe -m pytest -q` and `.\.venv\Scripts\python.exe -m ruff check src tests`.
- UI changes: also check the rendered app (Playwright with `channel="msedge"`) at 1920×1080, 1600×900, 1366×768.
- Keep `TASKS.md` status up to date. Record blockers there.
- Data downloads are throttled and cached in `data/raw`; ingestion is resumable.
