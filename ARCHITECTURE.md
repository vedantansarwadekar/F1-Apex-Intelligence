# Architecture

```
            ┌──────────────── ingestion (throttled, cached, resumable) ─────────────────┐
 Jolpica ──►│ jolpica.py   OpenF1 ──► openf1_loader.py   MultiViewer   radio.py (Whisper) │
            └───────────────┬───────────────────────────────────────────────────────────┘
                            ▼  processing (status, time parsing, derived fields)
                 validation (schemas.py / validators.py)  ─► Parquet warehouse + DuckDB views
                            │                               SQLite metadata (ingestion log, runs, jobs)
                            ▼
                    DataCatalog (one dataset: real | synthetic)
          ┌─────────────┬──────────────┬───────────────┬──────────────┬──────────────┐
          ▼             ▼              ▼               ▼              ▼              ▼
     analytics      features       models/*         strategy       simulation      nlp / rag
 (historical,     (race, lap,   race_prediction,  (model, calib,  (race_sim,     (labeling, tone,
  telemetry)       risk)        lap_time, tyre,    engine, dp,     builder)       documents, index)
                                safety_car, dnf,   rl)
                                radio_nlp
          └─────────────┴──────────────┴───────┬───────┴──────────────┴──────────────┘
                                               ▼
                                agents (entities, tools, llm, engineer)
                                               ▼
                         dashboard (command-center shell, 14 pages + settings, theme engine, components, jobs)
```

## Package layout (`src/apex`)

| Package | Responsibility |
|---|---|
| `config/settings.py` | YAML config + `configs/local.yaml` + `APEX_SECTION__KEY` env overrides |
| `utils/` | logging, paths (all derived from `data.root`), throttled cached HTTP client |
| `data/ingestion/` | `jolpica.py`, `openf1.py` + `openf1_loader.py`, `fastf1_loader.py` (optional), `radio.py` |
| `data/processing/` | status categorisation, lap-time parsing |
| `data/validation/` | unified schemas, coercion, validation reports |
| `data/storage/` | `Warehouse` (Parquet + DuckDB views, upsert, telemetry files), `MetadataStore` (SQLite) |
| `data/synthetic/` | procedural tracks + race generator (fictional entities) |
| `data/catalog.py` | the only data-access layer used by models and UI; dataset/mode resolution; status |
| `analytics/` | historical statistics (bootstrap CI, sign tests, trends), telemetry comparison, corners & section analysis, driver / constructor / circuit profiles (`profiles.py`) |
| `features/` | leakage-safe race features, lap forecasting pairs/windows, Safety Car race-state features |
| `models/` | `common.py` (metrics, cards, artifacts, tracker) + one sub-package per research question |
| `strategy/` | race-time model, calibration from data, deterministic & Monte Carlo evaluation, DP, RL |
| `simulation/` | vectorised multi-car Monte Carlo race simulator and its input builder |
| `nlp/` | radio taxonomy + labelling functions, tone heuristics |
| `rag/` | document collection (docs, primers, race reports, Wikipedia, user files), chunking, FAISS index, hybrid retrieval, evaluation |
| `agents/` | entity resolution, analytical tools, Ollama client, Race Engineer orchestrator + grounding check |
| `dashboard/` | app factory/router, theme tokens + Plotly template, components, background jobs, `pages/` (see below) |
| `cli.py` | `python -m apex <command>` |

## Dashboard (command center)

| Module | Role |
|---|---|
| `shell.py` | page registry (`PAGES`: path, module, title, icon, code, nav group), route aliases, header (global slicers, status, search, reset, settings), collapsible sidebar, `frame()` layout |
| `app.py` | app factory, router (`layout(state)` per page), global-state callbacks, focus / drill-through / search / reset, theme-engine callback, `/media/drivers/<file>` route for cached portraits |
| `theme.py` | design tokens (palette, fonts), validated categorical / sequential / diverging scales, compound colours + symbols, the `apex_holo` Plotly template, `emphasis()` for cross-highlighting |
| `themes.py` | **theme engine**: `configs/themes.yaml` registry (current + historical teams), WCAG contrast correction (`ensure_contrast`), `resolve_theme(state)` → CSS custom properties, circuit outline SVG watermark |
| `components.py` | ApexPanel, ApexKPI / strip, ApexChart (`graph`), DriverProfileCard, ConstructorProfileCard, portrait with monogram fallback, team mark, RiskIndicator, tables, export button |
| `figures.py` | CircuitMap (rotated MultiViewer geometry with glow, turns, overlays), StrategyTimeline (stint Gantt), standings bars, points progression, lap chart |
| `data.py` | dashboard-side helpers over the `DataCatalog` (slicer options, search index, portraits, model status) |
| `pages/` | one module per page; each exposes `layout(state)` and its own callbacks; `_common.py` holds focus / drill helpers |
| `assets/` | `apex.css` (all styling, responsive breakpoints 1920/1600/1440/1100/860), bundled Chakra Petch font (OFL), SVG icons |

**Global state.** `apex-state` (session store) holds `season`, `race_id`, `session` (written by the header
slicers) and `focus` + `driver_id` / `constructor_id` / `circuit_id`. Pages read the slicers as callback inputs and
write focus through pattern-matching ids `{"type": "focus", "kind", "page"}`; drill-through buttons/cards use
`{"type": "drill", "kind", "id"}` (an optional `|suffix` keeps ids unique) and navigate to the profile page. Pages
with their own race selector (strategy, tyres, risk, radio, race intelligence) follow the header race whenever it is
a valid option. The theme callback converts the focus into CSS variables on `#apex-shell` - no JavaScript is written.

## Key design decisions

| Decision | Reason |
|---|---|
| Dash + Plotly, custom CSS, no Bootstrap | Python-only UI; motorsport look without a generic component theme |
| Theme via CSS custom properties set from a callback | dynamic team/driver/circuit themes without client-side JavaScript |
| Team colours only as accents, contrast-corrected | brand colours fail contrast on dark panels; text uses a lightened variant (≥ 4.5:1), marks ≥ 3:1 |
| Parquet + DuckDB | columnar analytics, zero server; SQL access for ad-hoc queries (`Warehouse.sql`) |
| SQLite tracker instead of MLflow | single-user local app; avoids a heavy dependency tree; runs listed in Model Evaluation |
| Native TreeSHAP (LightGBM/XGBoost `pred_contrib`) instead of `shap` | identical algorithm, no extra dependency |
| OpenF1 default instead of FastF1 | live-timing archive now needs F1 sign-in (HTTP 401) |
| Ollama REST client, no LangChain | tool calling needs ~60 lines; fewer moving parts |
| Deterministic tool router fallback | the assistant works without any LLM; numbers always come from tools |
| sentence-transformers MiniLM + FAISS, TF-IDF/LSA fallback | CPU-friendly; works offline |
| Not used: spaCy, Polars, CatBoost, sktime, LangChain, MLflow | not required by the chosen methods (TF-IDF tokenisation, pandas/DuckDB, LightGBM/XGBoost, statsmodels) |
| CPU PyTorch, tiny sequence models | 7.8 GB RAM, MX230 GPU is too small to be useful |

## Dataset separation

`DataCatalog(dataset)` is bound to one of `real` / `synthetic`. Model artifacts live in `data/models/<dataset>`,
RAG indexes in `data/rag/<dataset>`. The dashboard resolves the active dataset from the Settings page override
(`data/app_state.json`) or `data.mode` (auto -> real if available).

## Extending

* New data source: add an ingestion module that writes unified tables through `Warehouse.upsert` (validated).
* New model: build features from the catalog, evaluate chronologically, save artifact + `ModelCard`; it then
  appears automatically in Model Evaluation (add it to `EXPECTED` there to show "unavailable" before training).
* New assistant capability: add a function returning `ToolResult` in `agents/tools.py`, register it in
  `TOOL_SPECS`, and add a routing rule in `agents/engineer.py`.
