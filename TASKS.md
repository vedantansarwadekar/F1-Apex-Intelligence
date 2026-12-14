# TASKS

Legend: [x] done · [~] in progress · [ ] todo · [!] blocked (reason recorded)

## Phase 0 - Setup
- [x] Inspect workspace / Python / hardware (3.11 venv, CPU-only, 7.8 GB RAM)
- [x] pyproject.toml, configs/default.yaml, CLAUDE.md, PROJECT_PLAN.md, TASKS.md
- [x] Dependencies installed (core + torch CPU + SB3 + sentence-transformers + faiss + faster-whisper)

## Phase 1 - Data engineering
- [x] Settings loader (YAML + local + env overrides), paths, logging
- [x] Throttled, disk-cached HTTP client with 429/5xx backoff
- [x] Jolpica ingestion 2014-2026 (schedule, results, sprint, qualifying, pit stops 2019+)
- [!] FastF1 ingestion - live-timing archive returns HTTP 401 without F1 account sign-in. Loader kept as optional
      path (needs user's F1 credentials). Fallback implemented: OpenF1.
- [x] OpenF1 ingestion 2023-2026 (89 races: laps, stints, pit, race control, weather), derived track status & events
- [x] Telemetry (OpenF1 car_data + location) for 2024 British/Monaco/Italian qualifying + British race; on-demand lap fetch
- [x] MultiViewer circuit geometry (corners, marshal sectors, layouts)
- [x] Team radio: OpenF1 clip list (3,385 clips 2024-2025) + local faster-whisper transcription (849 transcribed;
      default cap 800 per run, chronological -> opening 2024 races)
- [x] Wikipedia circuit summaries (CC BY-SA) for RAG
- [x] Unified schemas + validation on write; Parquet warehouse + DuckDB views; SQLite metadata
- [x] Synthetic demo dataset (fictional entities, telemetry, radio)
- [x] Data catalog with real/demo mode switching

## Phase 2-3 - Analytics
- [x] Historical analytics (standings incl. sprint, summaries, teammate sign tests, quali gaps, circuits, pit stops, DNFs, bootstrap consistency, trends)
- [x] Telemetry analytics (resampling, delta time, corner metrics with projected corner distances, mini-sectors)

## Phase 4 - Race prediction
- [x] Leakage-safe features (pre/post qualifying) + leakage unit tests
- [x] Win / podium / points / position (+quantiles) / DNF / pole / quali-gap models, season rolling-origin backtests
- [x] TreeSHAP explanations, global importance, calibration, Optuna option
- [x] Upcoming-race predictions (2026 Brazilian GP is the next race in the schedule)

## Phase 5 - Lap time & tyres
- [x] Forecast pairs, sequence windows, chronological race split
- [x] Naive/MA/trend/Ridge/RF/LightGBM/XGBoost/ARIMA/LSTM/GRU/TCN/Transformer + multi-horizon LightGBM
- [x] Per-stint and pooled degradation models; pit-loss estimation

## Phase 6 - Strategy
- [x] Race-time model + calibration with provenance
- [x] Enumeration, rule-based baseline, Monte Carlo (CRN), DP (MDP), undercut/overcut, SC decision
- [x] RL (PPO) with safety layer, evaluated vs DP & rule-based on 17 held-out 2026 races (real): legal in 100% of
      episodes, but higher regret than the rule-based heuristic - reported as-is

## Phase 7 - Race risk
- [x] SC / VSC / any next-5-laps models (base vs full features), rare-event metrics, event recall
- [x] DNF survival (KM, Cox), cause-specific where causes recorded
- [x] Incident map (marshal sectors / turns)

## Phase 8 - Radio NLP
- [x] Taxonomy, labelling functions, tone heuristics, TF-IDF LR/SVM, optional DistilBERT
- [x] Temporal alignment + pit-prediction experiment
- [x] Real-data training; 150-row gold set (single AI annotator); abstain-aware weak supervision; deployed
      predictor chosen on gold set (keyword rules won: macro-F1 0.594 vs <= 0.50 for classifiers/hybrids/DistilBERT)

## Phase 9-10 - RAG, engineer, simulator
- [x] Documents (docs, primers, race reports, Wikipedia, user files), chunking, MiniLM + FAISS, hybrid retrieval, evaluation
- [x] Tools, entity resolution, deterministic router, Ollama tool-calling client, grounding check
- [!] Ollama not installed on this machine - LLM mode untested end-to-end; deterministic mode tested
- [x] Vectorised Monte Carlo race simulator with coherent SC/DNF coupling; scenario & focus-strategy comparison
- [x] Real-data RAG index (315 docs, 1,007 chunks; recall@5 0.98, MRR 0.95 on 48 questions)

## Phase 11 - Dashboard
- [x] App shell, 12 pages, theme (validated palette), components, background jobs
- [x] Visual QA with Playwright + Edge (demo data); callback errors fixed
- [x] Final visual QA on real data (all 12 pages + engineer chat, strategy SC scenario, simulator scenario,
      radio classifier exercised in Edge via Playwright; no callback errors)

## Phase 14 - Command-center UI redesign (2026-11-06)
- [x] Design system "Apex holographic": tokens, Chakra Petch (OFL, bundled), SVG icons, panels, KPI strips, grid bg
- [x] Shell: header slicers (season / GP / session), data + model status, global search, reset, settings; collapsible sidebar
- [x] Global state + cross-filtering (focus driver / constructor / circuit), drill-through cards/buttons, route aliases
- [x] Theme engine: `configs/themes.yaml` registry (current + historical teams), contrast correction, circuit watermark
- [x] 14 pages: Command Center, Race Intelligence (forecast + simulator), Driver / Constructor / Circuit profiles,
      Race Weekend (replay), Telemetry Lab (section selection), Tyres, Pit Strategy (custom plan, Gantt, projection),
      Safety Car & DNF (pre-race indicators), Radio (message context), Championship, Engineer workspace, Evaluation
- [x] History ingestion 1950-2013 + official standings + circuit history (`ingest history`); standings backfill merges by season
- [x] Portraits: Wikimedia-Commons-only lead images (`ingest media`); non-Commons (possibly non-free) files rejected
- [x] Honesty fixes found in QA: titles only for complete seasons (2026 standings are provisional); running position
      blanked on laps where OpenF1 lacks rows for running cars (4,657 rows) instead of a compressed rank
- [x] QA: 15 pages × 1920×1080 / 1600×900 / 1366×768 with Playwright + Edge (no callback/console errors, no horizontal
      overflow); 17 interaction paths (focus, search, drill-through, map clicks, replay, sections, custom plan, engineer)
- [!] Lap-time / risk models were trained before the position repair; retrain (`python -m apex train laptime|risk`)
      to refresh their cards (positions are one feature among many)
- [!] Dev machine has 7.8 GB RAM: cold server start takes 30-240 s under memory pressure; warm page loads 4-15 s

## Phase 12-13 - Tests & docs
- [x] Test suite (unit, data, models, simulation, integration) - fast suite passing
- [x] ruff clean, mypy (pragmatic profile) clean
- [x] README, INSTALLATION, ARCHITECTURE, DATA_SOURCES, RESEARCH_METHODOLOGY, MODEL_DOCUMENTATION, LIMITATIONS, CONTRIBUTING
- [x] docs/MODEL_RESULTS.md exported from real-data model cards
- [x] Synthetic dataset regenerated with final track generator; synthetic models retrained (RL retrain last)

## Possible next steps (not done)
- Transcribe more radio clips spread across 2024-2026 (raise `data.radio.transcription.max_clips`).
- Store telemetry for more sessions (only 4 stored) so Circuit speed layers / corner detail cover more venues.
- Pit-stop history before 2014 (`ingest_jolpica(pitstop_seasons=...)`, Jolpica publishes from 2011).
- Install Ollama + `qwen2.5:3b` to enable LLM prose answers (tool calling path implemented, untested here).
- Provide F1 account credentials to FastF1 to add 2018-2022 timing data.
- Longer PPO training / reward shaping; traffic-aware strategy simulator.
- [!] Docker image not built (Docker not installed)
