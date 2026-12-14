# F1 Apex Intelligence

**AI-powered race analytics & strategy platform** - local-first, Python-only, CPU-friendly.

Historical analytics, telemetry comparison, qualifying/race prediction with explanations, lap-time and tyre
degradation forecasting, strategy optimisation (rule-based, Monte Carlo, dynamic programming, reinforcement
learning), Safety Car / DNF risk, team-radio NLP, a Monte Carlo race simulator and a RAG-grounded **Apex Race
Engineer** - in one Dash + Plotly application.

> All numbers shown come from data, trained models or simulators. Untrained models are shown as
> *unavailable*. A clearly labelled **synthetic demo dataset** (fictional drivers, teams and circuits,
> seasons 2091-2094) lets every page work offline.

## Quick start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dl,nlp,dev]"

# Option A - offline demo (about 2 minutes + training)
.\.venv\Scripts\python.exe -m apex demo
.\.venv\Scripts\python.exe -m apex train all --dataset synthetic
.\.venv\Scripts\python.exe -m apex rag build --dataset synthetic

# Option B - real data (throttled downloads, ~45 min total, resumable)
.\.venv\Scripts\python.exe -m apex ingest jolpica     # results 2014-2026
.\.venv\Scripts\python.exe -m apex ingest openf1      # laps/race control/weather 2023-2026 + telemetry
.\.venv\Scripts\python.exe -m apex ingest history     # optional: results 1950-2013, official standings, circuit history (~30 min)
.\.venv\Scripts\python.exe -m apex ingest media       # optional: free-licensed (Wikimedia Commons) driver portraits
.\.venv\Scripts\python.exe -m apex ingest wiki        # optional: circuit summaries (Wikipedia, CC BY-SA)
.\.venv\Scripts\python.exe -m apex ingest radio       # optional: team radio + local Whisper transcription
.\.venv\Scripts\python.exe -m apex train all --dataset real
.\.venv\Scripts\python.exe -m apex rag build --dataset real

# Start the dashboard
.\.venv\Scripts\python.exe -m apex          # http://127.0.0.1:8050
```

Everything above can also be started from the **Settings** page (background jobs).

## Command center
The UI is a full-screen "holographic" command center (dark technical theme, thin borders, grid pattern): a top
bar with the **global slicers** (season · Grand Prix · session), data/model status, global search (drivers, teams,
circuits, pages), reset and settings, plus a collapsible icon sidebar. Selecting a driver, constructor or circuit
anywhere sets the **focus**: charts cross-highlight it, drill-through buttons/cards open its profile, and the
**theme engine** recolours the accent to the team colour (registry in `configs/themes.yaml`, contrast-corrected so
text stays ≥ 4.5:1) with the circuit outline as a faint background. Every chart exports PNG; tables export CSV.

| Code | Page | What it does |
|---|---|---|
| CMD-01 | Command Center | race situation + circuit map, title fight, standings (click to focus), intelligence feed, grid → finish |
| RIQ-02 | Race Intelligence | ML outcome forecasts (pre/post-qualifying, TreeSHAP, model comparison) + Monte Carlo race simulator (SC/rain scenarios, focus-driver strategies) |
| DRV-03 | Driver Profiles | portrait hero (Commons photo or monogram), career totals, clickable season timeline → team profile, points/championship/wins, finishing distribution, quali vs race, team journey, circuit heatmap (click → circuit record), teammates, rivalry |
| CON-04 | Constructor Profiles | team hero, clickable driver cards, season timeline, championship & wins, driver contribution treemap, season battle, performance heatmap, dominance, driver-movement Sankey, team-driver network |
| CIR-05 | Circuit Intelligence | MultiViewer map (turns / marshal sectors / measured speed; click a turn), history (first race, all-time count), lap-record evolution, most successful drivers/teams (cross-highlight), pole → win, unpredictability, overtaking, SC history, pit lane, driver comparison, venue summary |
| RWA-06 | Race Weekend Analytics | follows the header session (Race / Qualifying / Sprint): KPIs, podium, lap-by-lap positions, grid → finish, lap replay (slider + play), pace, strategy timeline, race-control timeline, classification |
| TEL-07 | Telemetry Lab | central track map (dominance / speed / Δ speed), section selection (sector, corner, map click, chart drag) → highlighted map, synchronized speed/Δt/throttle/brake/gear/DRS stack, section analysis, corner table |
| TYR-08 | Tyre Degradation | stint fits, pooled degradation curves with CIs, driver comparison, 5-lap forecasts, model comparison |
| STR-09 | Pit Strategy | calibrated strategy engine: KPIs, custom plan builder, strategy Gantt, race trace, pit-window curves, degradation model, DP SC response, Monte Carlo, undercut/overcut, RL vs DP, multi-car position projection |
| RSK-10 | Safety Car & DNF | pre-race P(SC)/P(VSC)/P(retirement) indicators with explanations, driver risk ranking, circuit × season heatmap, out-of-sample SC timeline, calibration, survival curves, Cox model, incident map |
| RAD-11 | Radio Intelligence | team/driver/category filters, radio timeline vs laps (click → message context: tyre, position, stops, neutralisations, race control, telemetry), lap-time correlation, tone, classifier evaluation, live classifier |
| CHP-12 | Championship Analytics | title fight KPIs, points progression, standings, position bump chart, wins/podiums/poles, constructors, teammates & form, qualifying, pit stops & DNFs, consistency |
| ENG-13 | Apex Race Engineer | workspace: live context + suggested queries, conversation with tool-execution chips, charts of tool outputs, sources, tool trace and grounding |
| EVL-14 | Model Evaluation | model cards: research question, data, features, validation, metrics, limitations; run history |
| SYS-00 | Settings | data mode, jobs (ingest/train/index), validation, LLM status, configuration |

Old routes (`/historical`, `/predictor`, `/simulator`, `/overview`) redirect to their new pages.

## CLI
```
python -m apex serve [--port 8050]        python -m apex status
python -m apex demo                       python -m apex validate
python -m apex ingest {jolpica,openf1,history,media,radio,wiki,fastf1,all}
python -m apex train {all,race,laptime,strategy,risk,radio,rl} [--dataset real|synthetic] [--tune]
python -m apex rag build [--dataset ...]
```

## Documentation
[INSTALLATION](INSTALLATION.md) · [ARCHITECTURE](ARCHITECTURE.md) · [DATA_SOURCES](DATA_SOURCES.md) ·
[RESEARCH_METHODOLOGY](RESEARCH_METHODOLOGY.md) · [MODEL_DOCUMENTATION](MODEL_DOCUMENTATION.md) ·
[LIMITATIONS](LIMITATIONS.md) · [PROJECT_PLAN](PROJECT_PLAN.md) · [TASKS](TASKS.md) · [CONTRIBUTING](CONTRIBUTING.md)

## Data & licensing notes
Data from Jolpica-F1 and OpenF1 (unofficial, free APIs); circuit geometry from the MultiViewer API. F1 team
radio audio and derived transcripts are © Formula One and processed locally for personal, non-commercial
research only - they are never committed or redistributed. Driver portraits are Wikipedia lead images hosted on
Wikimedia Commons only (free licences; attribution shown, licence per file on its Commons page); no team logos or
official F1 imagery are used - teams are shown with monogram marks and approximate colours. Fonts: Chakra Petch
(SIL OFL 1.1, bundled). This project is not affiliated with Formula 1.
