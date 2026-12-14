# Limitations

Honest constraints of the data, models and platform. They are also surfaced in the UI next to the relevant
charts and in each model card.

## Data
* **Coverage.** Lap timing, race control, weather and telemetry come from OpenF1 and start in 2023. Results
  (Jolpica) go back further (default 2014). FastF1 would allow 2018-2022 timing but needs an F1 account
  sign-in since the live-timing archive returns HTTP 401.
* **Retirement causes.** Jolpica records most 2024+ retirements as "Retired"; cause-specific DNF analysis is
  restricted to seasons with recorded causes.
* **OpenF1 derived fields.** Tyre life, running position and per-lap track status are derived (see
  DATA_SOURCES.md). Lap 1 durations are often missing. `is_accurate` is a proxy for FastF1's flag.
* **Telemetry.** ~3.7 Hz car data, brake on/off only, no tyre forces, suspension, steering, ride height or
  aerodynamic loads. Distance is integrated from speed. The Telemetry Lab describes *what* the car did, not a
  vehicle-dynamics explanation.
* **Team radio.** Only broadcast clips are published (a biased sample); transcripts are automatic (Whisper
  base.en) and contain errors (e.g. "safety guard" for "safety car"); audio/transcripts are © Formula One and kept
  local for personal research. By default only the first 800 clips (in chronological order: the opening ~8 races
  of 2024) are transcribed, so radio experiments cover few races. The gold set (150 transcripts) was annotated by
  the development agent (an AI) as a single annotator from transcript text only - indicative, not authoritative.
* **Entry list for upcoming races** is assumed equal to the latest race; qualifying is not yet known for
  pre-qualifying predictions; grid penalties after qualifying are only known post-qualifying.
* **Historical results (1950-2013)** are used for profiles and championship views only. Qualifying exists from
  1994 (earlier "poles" are grid P1); fastest laps are published from 2004, so "fastest race lap in dataset" is not
  the official FIA lap record and layouts changed over time; pre-1991 points with dropped scores differ from summed
  race points (the official standings table is used where it matters and labelled).
* **Circuit geometry** comes from MultiViewer and covers venues raced in the OpenF1 era (2023+); older circuits
  have no map. Track length is the length of that polyline (approximate, labelled DERIVED). Sector boundaries in
  the Telemetry Lab are derived from official sector times along the lap, not surveyed timing-loop positions.
* **Portraits** exist only where the Wikipedia lead image is a Commons file; many historical drivers have none
  and show a monogram. Team colours in `configs/themes.yaml` approximate public livery identity and are
  contrast-corrected for the dark UI, so they are not exact brand colours; no team logos are shown.

## Models
* **Regulation changes** (2014, 2017, 2022, 2026) reset the competitive order. Lagged rolling form adapts only
  after several races; per-season backtest metrics show the effect.
* **DNF prediction** has little skill beyond base rates - retirements are largely random given public data.
* **Safety Car prediction** is fundamentally limited: most deployments follow sudden crashes. Models using
  race-control yellow flags react seconds before deployment; they are reported separately.
* **Tyre degradation** estimates are associations under a linear model. Fuel burn, track evolution, traffic,
  driver management, wind and temperature all confound lap times; the pooled lap trend contains fuel + track
  evolution together.
* **Lap-time forecasting** excludes wet / intermediate laps and neutralised laps; traffic is a gap-at-the-line
  proxy.
* **Radio classification** on real data is trained on weak labels; agreement with weak labels is not accuracy.
  Gold-set metrics come from a small single-annotator sample.
* **Synthetic dataset** metrics describe a simple generator, not Formula 1.

## Strategy & simulation
* The strategy simulator is single-car (no traffic, no rival reactions); "optimal" means optimal for that
  simulator and its parameters (DP). RL is evaluated against DP and the rule-based baseline on held-out races; in
  the delivered run the PPO agent did **not** beat the rule-based heuristic on average (see Model Evaluation), and
  it relies on a safety layer that forces the mandatory second-compound stop when the agent omits it.
* Some degradation estimates are counter-intuitive (e.g. SOFT slope below MEDIUM at a circuit) because softs
  are typically used on heavy-fuel opening stints and are confounded with traffic; such estimates feed the
  strategy simulator unchanged and are shown with their provenance.
* Several parameters are ASSUMPTIONS (SC pit-loss factor, SC lap-time factor, rain penalties, incident share of
  retirements, P(SC | incident), race-day form noise, dirty-air penalty). They are configurable and labelled.
* The race simulator's overtaking model is a heuristic; its "overtaking ease" is estimated from green-flag
  position changes and saturates on easy-overtaking circuits.

## Platform
* Local, single-user Dash development server; background jobs run one at a time in-process.
* The UI targets desktop widths (1366-1920 px, tested at 1920×1080, 1600×900 and 1366×768); narrower layouts
  stack panels but are not optimised for phones. Heavy pages (constructor history, position projections) take a
  few seconds on CPU; Monte Carlo projections are button-triggered.
* Pre-race P(SC) / P(VSC) indicators on the risk page are Poisson transforms of shrunk circuit rates (derived
  estimates, labelled as such), not outputs of the per-lap Safety Car model.
* The AI Race Engineer needs a local Ollama model for prose answers; without it, it runs in deterministic
  mode. Small local LLMs can still misinterpret questions; the grounding check flags numbers that do not appear
  in tool outputs but cannot verify reasoning.
* Docker configuration is provided but was not tested on the development machine (Docker not installed).
